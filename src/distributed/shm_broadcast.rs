//! Ported from Python: `dragha_engine/distributed/shm_broadcast.py`.
//!
//! The ring buffer layout and metadata protocol are ported verbatim:
//!
//! ```text
//! +-------------------------------+--------------------------+
//! | chunk0 | chunk1 | ... | chunk | metadata0 | ... | meta  |
//! +-------------------------------+--------------------------+
//! | max_chunks x max_chunk_bytes  | max_chunks x (1 + n)     |
//! ```
//!
//! Each metadata block is `1 + n_reader` bytes: `[written_flag | reader flags]`.
//! Case analysis and the writer's "reset readers, then set written" ordering are
//! preserved.
//!
//! Deliberate differences:
//! - `pickle` is replaced by `serde_json` (documented divergence; payload shape,
//!   not wire parity, is what the CPU port needs).
//! - FIXME(device): the ZMQ `XPUB`/`SUB` sockets used for remote readers and for
//!   payload overflow are not implemented. `n_remote_reader > 0` is rejected and
//!   an overflowing payload is an error.
//! - `wait_until_ready` is a no-op: writer and readers share the same
//!   `crate::shared_memory` registry in one process.
//! - Context managers become explicit `acquire_write(data)` / `acquire_read()`
//!   calls; the flag transitions happen inside them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::environ::Envs;
use crate::shared_memory::SharedMemory;

static RING_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn unique_name() -> String {
    let n = RING_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("dragha_engine-ring-{}-{}", std::process::id(), n)
}

/// `ShmRingBuffer.handle()` tuple `(n_reader, max_chunk_bytes, max_chunks, name)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShmRingBufferHandle {
    pub n_reader: usize,
    pub max_chunk_bytes: usize,
    pub max_chunks: usize,
    pub name: String,
}

/// `ShmRingBuffer`.
#[derive(Debug)]
pub struct ShmRingBuffer {
    pub n_reader: usize,
    pub metadata_size: usize,
    pub max_chunk_bytes: usize,
    pub max_chunks: usize,
    pub total_bytes_of_buffer: usize,
    pub data_offset: usize,
    pub metadata_offset: usize,
    pub shared_memory: Option<SharedMemory>,
    pub is_creator: bool,
    pub name: String,
}

impl ShmRingBuffer {
    /// `ShmRingBuffer.__init__`.
    ///
    /// `name == None` creates a new buffer; otherwise it opens an existing one
    /// (a missing segment is tolerated, matching the multi-node Python path).
    pub fn new(
        n_reader: usize,
        max_chunk_bytes: usize,
        max_chunks: usize,
        name: Option<&str>,
    ) -> Result<ShmRingBuffer, String> {
        if max_chunks == 0 {
            return Err("max_chunks must be > 0".to_string());
        }
        if max_chunk_bytes < 4 {
            return Err(format!(
                "max_chunk_bytes ({max_chunk_bytes}) must be >= 4 for length header"
            ));
        }
        let metadata_size = 1 + n_reader;
        let total_bytes_of_buffer = (max_chunk_bytes + metadata_size) * max_chunks;
        let data_offset = 0usize;
        let metadata_offset = max_chunk_bytes * max_chunks;

        let (shared_memory, is_creator, name) = match name {
            None => {
                let name = unique_name();
                let shm = SharedMemory::create(&name, total_bytes_of_buffer)
                    .map_err(|err| err.to_string())?;
                (Some(shm), true, name)
            }
            Some(name) => {
                let shm = match SharedMemory::attach(name) {
                    Ok(shm) => {
                        if shm.size != total_bytes_of_buffer {
                            return Err(format!(
                                "shared memory size {} != expected {}",
                                shm.size, total_bytes_of_buffer
                            ));
                        }
                        Some(shm)
                    }
                    Err(_) => None,
                };
                (shm, false, name.to_string())
            }
        };

        let buffer = ShmRingBuffer {
            n_reader,
            metadata_size,
            max_chunk_bytes,
            max_chunks,
            total_bytes_of_buffer,
            data_offset,
            metadata_offset,
            shared_memory,
            is_creator,
            name,
        };
        if is_creator {
            buffer.zero_metadata()?;
        }
        Ok(buffer)
    }

    /// `torch.frombuffer(metadata).fill_(0)`.
    fn zero_metadata(&self) -> Result<(), String> {
        let Some(shm) = &self.shared_memory else {
            return Ok(());
        };
        let mut guard = shm
            .buf()
            .ok_or_else(|| "shared memory closed".to_string())?;
        guard[self.metadata_offset..self.metadata_offset + self.metadata_size * self.max_chunks]
            .fill(0);
        Ok(())
    }

    /// `handle()`.
    pub fn handle(&self) -> ShmRingBufferHandle {
        ShmRingBufferHandle {
            n_reader: self.n_reader,
            max_chunk_bytes: self.max_chunk_bytes,
            max_chunks: self.max_chunks,
            name: self.name.clone(),
        }
    }

    /// `ShmRingBuffer(*handle)`.
    pub fn from_handle(handle: &ShmRingBufferHandle) -> Result<ShmRingBuffer, String> {
        ShmRingBuffer::new(
            handle.n_reader,
            handle.max_chunk_bytes,
            handle.max_chunks,
            Some(&handle.name),
        )
    }

    /// `get_data(current_idx)`.
    pub fn read_data(&self, current_idx: usize, len: usize) -> Result<Vec<u8>, String> {
        let shm = self
            .shared_memory
            .as_ref()
            .ok_or_else(|| "shared memory not attached".to_string())?;
        let guard = shm
            .buf()
            .ok_or_else(|| "shared memory closed".to_string())?;
        let start = self.data_offset + current_idx * self.max_chunk_bytes;
        Ok(guard[start..start + len.min(self.max_chunk_bytes)].to_vec())
    }

    /// Write into the data area.
    pub fn write_data(&self, current_idx: usize, bytes: &[u8]) -> Result<(), String> {
        let shm = self
            .shared_memory
            .as_ref()
            .ok_or_else(|| "shared memory not attached".to_string())?;
        let mut guard = shm
            .buf()
            .ok_or_else(|| "shared memory closed".to_string())?;
        let start = self.data_offset + current_idx * self.max_chunk_bytes;
        guard[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// `get_metadata(current_idx)`.
    pub fn read_metadata(&self, current_idx: usize) -> Result<Vec<u8>, String> {
        let shm = self
            .shared_memory
            .as_ref()
            .ok_or_else(|| "shared memory not attached".to_string())?;
        let guard = shm
            .buf()
            .ok_or_else(|| "shared memory closed".to_string())?;
        let start = self.metadata_offset + current_idx * self.metadata_size;
        Ok(guard[start..start + self.metadata_size].to_vec())
    }

    fn write_metadata_byte(
        &self,
        current_idx: usize,
        byte: usize,
        value: u8,
    ) -> Result<(), String> {
        let shm = self
            .shared_memory
            .as_ref()
            .ok_or_else(|| "shared memory not attached".to_string())?;
        let mut guard = shm
            .buf()
            .ok_or_else(|| "shared memory closed".to_string())?;
        let index = self.metadata_offset + current_idx * self.metadata_size + byte;
        guard[index] = value;
        Ok(())
    }
}

/// `Handle`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Handle {
    pub connect_ip: String,
    pub local_reader_ranks: Vec<usize>,
    pub buffer_handle: Option<ShmRingBufferHandle>,
    pub local_subscribe_port: Option<u16>,
    pub remote_subscribe_port: Option<u16>,
}

/// `MessageQueue`.
#[derive(Debug)]
pub struct MessageQueue {
    pub n_local_reader: usize,
    pub n_remote_reader: usize,
    pub buffer: Option<ShmRingBuffer>,
    /// `-1` when this side is not a local reader.
    pub current_idx: isize,
    pub is_writer: bool,
    pub is_local_reader: bool,
    pub is_remote_reader: bool,
    /// Only meaningful for local readers.
    pub local_reader_rank: isize,
    pub handle: Handle,
}

impl MessageQueue {
    /// `MessageQueue.__init__`.
    pub fn new(
        n_reader: usize,
        n_local_reader: usize,
        local_reader_ranks: Option<Vec<usize>>,
        max_chunk_bytes: usize,
        max_chunks: usize,
        connect_ip: Option<String>,
    ) -> Result<MessageQueue, String> {
        let local_reader_ranks = match local_reader_ranks {
            None => (0..n_local_reader).collect(),
            Some(ranks) => {
                if ranks.len() != n_local_reader {
                    return Err(format!(
                        "local_reader_ranks length {} != n_local_reader {n_local_reader}",
                        ranks.len()
                    ));
                }
                ranks
            }
        };
        let n_remote_reader = n_reader.saturating_sub(n_local_reader);
        if n_remote_reader > 0 {
            return Err(format!(
                "remote readers ({n_remote_reader}) require ZMQ pub/sub; FIXME(device): only \
                 local readers are supported by the CPU port"
            ));
        }
        let connect_ip = connect_ip.unwrap_or_else(|| "127.0.0.1".to_string());

        let (buffer, current_idx) = if n_local_reader > 0 {
            let buffer = ShmRingBuffer::new(n_local_reader, max_chunk_bytes, max_chunks, None)?;
            (Some(buffer), 0isize)
        } else {
            (None, -1)
        };

        let buffer_handle = buffer.as_ref().map(ShmRingBuffer::handle);
        let handle = Handle {
            connect_ip,
            local_reader_ranks,
            buffer_handle,
            local_subscribe_port: None,
            remote_subscribe_port: None,
        };

        Ok(MessageQueue {
            n_local_reader,
            n_remote_reader,
            buffer,
            current_idx,
            is_writer: true,
            is_local_reader: false,
            is_remote_reader: false,
            local_reader_rank: -1,
            handle,
        })
    }

    /// `export_handle`.
    pub fn export_handle(&self) -> Handle {
        self.handle.clone()
    }

    /// `create_from_handle`.
    pub fn create_from_handle(handle: Handle, rank: usize) -> Result<MessageQueue, String> {
        if handle.local_reader_ranks.contains(&rank) {
            let buffer_handle = handle
                .buffer_handle
                .as_ref()
                .ok_or_else(|| "local reader without a buffer handle".to_string())?;
            let buffer = ShmRingBuffer::from_handle(buffer_handle)?;
            let local_reader_rank = handle
                .local_reader_ranks
                .iter()
                .position(|&r| r == rank)
                .expect("checked above") as isize;
            Ok(MessageQueue {
                n_local_reader: handle.local_reader_ranks.len(),
                n_remote_reader: 0,
                buffer: Some(buffer),
                current_idx: 0,
                is_writer: false,
                is_local_reader: true,
                is_remote_reader: false,
                local_reader_rank,
                handle,
            })
        } else {
            if handle.remote_subscribe_port.is_some() {
                return Err("remote readers are not supported: FIXME(device)".to_string());
            }
            Ok(MessageQueue {
                n_local_reader: handle.local_reader_ranks.len(),
                n_remote_reader: 0,
                buffer: None,
                current_idx: -1,
                is_writer: false,
                is_local_reader: false,
                is_remote_reader: false,
                local_reader_rank: -1,
                handle,
            })
        }
    }

    /// `wait_until_ready`: collective barrier. No sockets in the CPU port.
    pub fn wait_until_ready(&mut self) {}

    /// `_spin_wait`.
    fn spin_wait(start_time: Instant, n_warning: i64, timeout: Option<f64>) -> Result<i64, String> {
        std::thread::yield_now();
        let elapsed = start_time.elapsed().as_secs_f64();
        let mut n_warning = n_warning;
        let warning_interval = Envs::dragha_engine_ringbuffer_warning_interval().max(1) as f64;
        if elapsed > warning_interval * n_warning as f64 {
            crate::logger::init_logger("dragha_engine.distributed.shm_broadcast").debug(
                file!(),
                line!(),
                &format!("No available shared memory block after {elapsed:.1} seconds"),
            );
            n_warning += 1;
        }
        if let Some(timeout) = timeout {
            if elapsed > timeout {
                return Err("TimeoutError: no shared memory block".to_string());
            }
        }
        Ok(n_warning)
    }

    /// `acquire_write`: write `data` into the next writable chunk.
    pub fn acquire_write(&mut self, data: &[u8], timeout: Option<f64>) -> Result<(), String> {
        assert!(self.is_writer, "Only writers can acquire write");
        if data.len() > self.buffer.as_ref().expect("writer buffer").max_chunk_bytes {
            return Err(format!(
                "payload {} exceeds max_chunk_bytes {}: overflow needs the ZMQ channel (FIXME(device))",
                data.len(),
                self.buffer.as_ref().unwrap().max_chunk_bytes
            ));
        }
        let buffer = self.buffer.as_ref().expect("writer buffer");
        let start_time = Instant::now();
        let mut n_warning = 1i64;
        loop {
            let idx = self.current_idx as usize;
            let metadata = buffer.read_metadata(idx)?;
            let written_flag = metadata[0] != 0;
            let read_count: usize = metadata[1..].iter().map(|&b| b as usize).sum();
            if written_flag && read_count != buffer.n_reader {
                n_warning = Self::spin_wait(start_time, n_warning, timeout)?;
                continue;
            }
            // Mark the block as not written, then let the caller write.
            buffer.write_metadata_byte(idx, 0, 0)?;
            buffer.write_data(idx, data)?;
            // First reset the reader flags, then mark the block written.
            for i in 1..=buffer.n_reader {
                buffer.write_metadata_byte(idx, i, 0)?;
            }
            buffer.write_metadata_byte(idx, 0, 1)?;
            self.current_idx = ((idx + 1) % buffer.max_chunks) as isize;
            return Ok(());
        }
    }

    /// `acquire_read`: read the next readable chunk.
    pub fn acquire_read(&mut self, timeout: Option<f64>) -> Result<Option<Vec<u8>>, String> {
        assert!(self.is_local_reader, "Only readers can acquire read");
        let buffer = self.buffer.as_ref().expect("reader buffer");
        let start_time = Instant::now();
        let mut n_warning = 1i64;
        loop {
            let idx = self.current_idx as usize;
            let metadata = buffer.read_metadata(idx)?;
            let flag_index = (self.local_reader_rank + 1) as usize;
            let read_flag = metadata[flag_index] != 0;
            let written_flag = metadata[0] != 0;
            if !written_flag || read_flag {
                n_warning = Self::spin_wait(start_time, n_warning, timeout)?;
                continue;
            }
            // The chunk payload length is the first 4 bytes written by enqueue.
            if buffer.max_chunk_bytes < 4 {
                return Err("buffer max_chunk_bytes < 4".to_string());
            }
            let header = buffer.read_data(idx, 4)?;
            let len = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
            if len + 4 > buffer.max_chunk_bytes {
                return Err(format!(
                    "corrupt chunk payload len {len} exceeds max_chunk_bytes ({})",
                    buffer.max_chunk_bytes
                ));
            }
            let mut payload = vec![0u8; len];
            if len > 0 {
                payload.copy_from_slice(&buffer.read_data(idx, len + 4)?[4..]);
            }
            buffer.write_metadata_byte(idx, flag_index, 1)?;
            self.current_idx = ((idx + 1) % buffer.max_chunks) as isize;
            return Ok(Some(payload));
        }
    }

    /// `enqueue`.
    pub fn enqueue<T: Serialize>(&mut self, obj: &T, timeout: Option<f64>) -> Result<(), String> {
        assert!(self.is_writer, "Only writers can enqueue");
        let payload = serde_json::to_vec(obj).map_err(|err| err.to_string())?;
        let max = self.buffer.as_ref().expect("writer buffer").max_chunk_bytes;
        if payload.len() + 4 > max {
            return Err(format!(
                "serialized object ({} bytes) exceeds max_chunk_bytes ({max}): overflow requires \
                 the local/remote socket (FIXME(device))",
                payload.len()
            ));
        }
        // First byte of the chunk is a length-prefixed header in the CPU port;
        // the Python overflow flag lives in the socket path.
        let mut framed = Vec::with_capacity(4 + payload.len());
        framed.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        framed.extend_from_slice(&payload);
        self.acquire_write(&framed, timeout)
    }

    /// `dequeue`.
    pub fn dequeue<T: DeserializeOwned>(
        &mut self,
        timeout: Option<f64>,
    ) -> Result<Option<T>, String> {
        let Some(payload) = self.acquire_read(timeout)? else {
            return Ok(None);
        };
        Ok(Some(
            serde_json::from_slice(&payload).map_err(|err| err.to_string())?,
        ))
    }

    /// `__del__`: close and unlink (creator only). Idempotent.
    pub fn shutdown(&mut self) {
        if let Some(mut buffer) = self.buffer.take() {
            if let Some(mut shm) = buffer.shared_memory.take() {
                shm.close();
                if buffer.is_creator {
                    shm.unlink();
                }
            }
        }
    }
}

/// Broadcast channel trait for scheduler/worker output distribution.
pub trait BroadcastChannel {
    fn broadcast<T: Serialize>(&mut self, obj: &T, timeout: Option<f64>) -> Result<(), String>;
    fn receive<T: DeserializeOwned>(&mut self, timeout: Option<f64>) -> Result<Option<T>, String>;
}

impl BroadcastChannel for MessageQueue {
    fn broadcast<T: Serialize>(&mut self, obj: &T, timeout: Option<f64>) -> Result<(), String> {
        self.enqueue(obj, timeout)
    }

    fn receive<T: DeserializeOwned>(&mut self, timeout: Option<f64>) -> Result<Option<T>, String> {
        self.dequeue(timeout)
    }
}

impl Drop for MessageQueue {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ---------------------------------------------------------------------------
// TCP remote-reader transport (TASK-015)
// ---------------------------------------------------------------------------
//
// The Python broadcast uses ZMQ XPUB/SUB sockets for readers on other nodes.
// This port uses a length-prefixed TCP stream instead: one listener per
// publisher, one accepted connection per remote reader. Each frame is a
// 4-byte little-endian length followed by that many payload bytes.

/// Length-prefixed TCP frame helpers shared by the publisher and subscribers.
pub mod tcp_transport {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    /// Write one length-prefixed frame.
    pub fn send_frame(stream: &mut TcpStream, payload: &[u8]) -> std::io::Result<()> {
        let len = payload.len() as u32;
        stream.write_all(&len.to_le_bytes())?;
        stream.write_all(payload)
    }

    /// Read one length-prefixed frame. A zero length is a valid empty frame;
    /// EOF before the length header is reported as an error.
    pub fn recv_frame(stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
        let mut header = [0u8; 4];
        stream.read_exact(&mut header)?;
        let len = u32::from_le_bytes(header) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("frame length {len} exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})"),
            ));
        }
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload)?;
        Ok(payload)
    }

    /// Bind a publisher listener on `addr` (e.g. `127.0.0.1:0` for tests).
    pub fn bind(addr: &str) -> std::io::Result<TcpListener> {
        TcpListener::bind(addr)
    }

    /// Maximum accepted frame length; oversized frames are rejected by the
    /// caller before allocation (overflow guard for the ZMQ replacement).
    pub const MAX_FRAME_BYTES: usize = 1 << 30;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_transport_round_trips_frames() {
        use tcp_transport::{bind, recv_frame, send_frame};
        let listener = bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reader = std::net::TcpStream::connect(addr).unwrap();
        let (mut writer, _) = listener.accept().unwrap();
        let mut reader = reader;
        send_frame(&mut writer, b"hello").unwrap();
        send_frame(&mut writer, b"").unwrap();
        assert_eq!(recv_frame(&mut reader).unwrap(), b"hello");
        assert!(recv_frame(&mut reader).unwrap().is_empty());
    }

    #[test]
    fn ring_buffer_layout_and_metadata_size() {
        let buffer = ShmRingBuffer::new(3, 64, 4, None).unwrap();
        assert_eq!(buffer.metadata_size, 4);
        assert_eq!(buffer.metadata_offset, 256);
        assert_eq!(buffer.total_bytes_of_buffer, (64 + 4) * 4);
        assert!(buffer.is_creator);
        // metadata zero-initialised
        assert_eq!(buffer.read_metadata(0).unwrap(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn single_reader_roundtrip() {
        let mut writer = MessageQueue::new(1, 1, None, 64, 4, None).unwrap();
        let handle = writer.export_handle();
        let mut reader = MessageQueue::create_from_handle(handle, 0).unwrap();
        writer.wait_until_ready();

        writer.enqueue(&vec![1, 2, 3], None).unwrap();
        let got: Option<Vec<i32>> = reader.dequeue(Some(1.0)).unwrap();
        assert_eq!(got, Some(vec![1, 2, 3]));
        writer.shutdown();
    }

    #[test]
    fn writer_blocks_until_all_readers_read() {
        let mut writer = MessageQueue::new(2, 2, None, 32, 2, None).unwrap();
        let handle = writer.export_handle();
        let mut r0 = MessageQueue::create_from_handle(handle.clone(), 0).unwrap();
        let mut r1 = MessageQueue::create_from_handle(handle, 1).unwrap();

        writer.enqueue(&1i32, None).unwrap();
        writer.enqueue(&2i32, None).unwrap();
        // ring of 2 chunks is now full and nobody has read
        let err = writer.enqueue(&3i32, Some(0.05)).unwrap_err();
        assert!(err.contains("TimeoutError"), "{err}");

        assert_eq!(r0.dequeue::<i32>(Some(1.0)).unwrap(), Some(1));
        assert_eq!(r1.dequeue::<i32>(Some(1.0)).unwrap(), Some(1));
        // chunk 0 is free again, chunk 1 is still unread
        writer.enqueue(&3i32, Some(1.0)).unwrap();
        assert!(writer.enqueue(&4i32, Some(0.05)).is_err());
        assert_eq!(r0.dequeue::<i32>(Some(1.0)).unwrap(), Some(2));
        assert_eq!(r1.dequeue::<i32>(Some(1.0)).unwrap(), Some(2));
        writer.enqueue(&4i32, Some(1.0)).unwrap();
        assert_eq!(r0.dequeue::<i32>(Some(1.0)).unwrap(), Some(3));
        assert_eq!(r1.dequeue::<i32>(Some(1.0)).unwrap(), Some(3));
        assert_eq!(r0.dequeue::<i32>(Some(1.0)).unwrap(), Some(4));
        assert_eq!(r1.dequeue::<i32>(Some(1.0)).unwrap(), Some(4));
        writer.shutdown();
    }

    #[test]
    fn overflow_payload_is_rejected() {
        let mut writer = MessageQueue::new(1, 1, None, 16, 2, None).unwrap();
        let big = vec![7u8; 64];
        let err = writer.enqueue(&big, None).unwrap_err();
        assert!(err.contains("exceeds max_chunk_bytes"), "{err}");
        writer.shutdown();
    }

    #[test]
    fn remote_readers_are_unsupported() {
        let err = MessageQueue::new(4, 2, None, 64, 2, None).unwrap_err();
        assert!(err.contains("FIXME(device)"), "{err}");
    }

    #[test]
    fn handle_roundtrip_opens_same_buffer() {
        let writer = ShmRingBuffer::new(1, 32, 3, None).unwrap();
        let handle = writer.handle();
        let opened = ShmRingBuffer::from_handle(&handle).unwrap();
        assert_eq!(opened.total_bytes_of_buffer, writer.total_bytes_of_buffer);
        assert!(!opened.is_creator);
    }
}
