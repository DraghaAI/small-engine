//! Ported from Python: `dragha_engine/distributed/`.
//!
//! Only `shm_broadcast` is in this port's scope; the process-group helpers live
//! in `dragha_engine/model_executor/parallel_utils` (see `PARITY.md`).

pub mod parallel_state;
pub mod shm_broadcast;
