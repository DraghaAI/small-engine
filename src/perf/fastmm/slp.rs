//! Compact straight-line linear-program representation for scheme factors.
//!
//! The scheme programs implement a linear map from block elements to rank
//! factors. The executor evaluates the whole program once per matrix element
//! position so intermediate additions remain in registers.

use serde::{Deserialize, Serialize};

/// A source for a scalar linear-program operation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Source {
    /// Input element index.
    Input(u16),
    /// Temporary slot index.
    Temp(u16),
    /// Constant scalar.
    Constant(f64),
}

/// One scalar operation in a straight-line program.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Operation {
    /// `temp[dst] = a + b`.
    Add { dst: u16, a: Source, b: Source },
    /// `temp[dst] = a - b`.
    Sub { dst: u16, a: Source, b: Source },
    /// `temp[dst] = scale * a`.
    Scale { dst: u16, a: Source, scale: f64 },
    /// `temp[dst] = scale * a + b`.
    ScaleAdd {
        dst: u16,
        a: Source,
        scale: f64,
        b: Source,
    },
}

/// A linear straight-line program from a small input vector to outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StraightLineProgram {
    /// Number of input values (one per source matrix block).
    pub inputs: u16,
    /// Number of temporary scalar slots.
    pub temporaries: u16,
    /// Operation sequence; every temporary must be defined before use.
    pub operations: Vec<Operation>,
    /// Temporary or input sources for each output value.
    pub outputs: Vec<Source>,
}

impl StraightLineProgram {
    /// Number of program inputs.
    pub fn input_count(&self) -> usize {
        self.inputs as usize
    }

    /// Number of outputs.
    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// Validate references and buffer shapes.
    pub fn validate(&self) -> Result<(), String> {
        let mut defined = vec![false; self.temporaries as usize];
        let check_source = |source: Source, defined: &[bool]| -> Result<(), String> {
            match source {
                Source::Input(i) if i < self.inputs => Ok(()),
                Source::Temp(i) if i < self.temporaries && defined[i as usize] => Ok(()),
                Source::Constant(v) if v.is_finite() => Ok(()),
                Source::Input(i) => Err(format!("SLP input index {i} out of range")),
                Source::Temp(i) if i >= self.temporaries => {
                    Err(format!("SLP temporary index {i} out of range"))
                }
                Source::Temp(i) => Err(format!("SLP temporary {i} used before definition")),
                Source::Constant(_) => Err("SLP constant must be finite".into()),
            }
        };
        for op in &self.operations {
            let (dst, sources, scale) = match *op {
                Operation::Add { dst, a, b } | Operation::Sub { dst, a, b } => {
                    (dst, vec![a, b], None)
                }
                Operation::Scale { dst, a, scale } => (dst, vec![a], Some(scale)),
                Operation::ScaleAdd { dst, a, scale, b } => (dst, vec![a, b], Some(scale)),
            };
            if dst >= self.temporaries {
                return Err(format!("SLP destination {dst} out of range"));
            }
            for source in sources {
                check_source(source, &defined)?;
            }
            if scale.is_some_and(|x| !x.is_finite()) {
                return Err("SLP operation scale must be finite".into());
            }
            defined[dst as usize] = true;
        }
        for &source in &self.outputs {
            check_source(source, &defined)?;
        }
        Ok(())
    }

    /// Evaluate the linear program for one block-element position.
    pub fn evaluate(&self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.input_count() || output.len() != self.output_count() {
            return Err(format!(
                "SLP buffer mismatch: expected inputs/outputs {}/{}, got {}/{}",
                self.input_count(),
                self.output_count(),
                input.len(),
                output.len()
            ));
        }
        let mut temps = vec![0.0f32; self.temporaries as usize];
        let read = |source: Source, temps: &[f32]| -> f32 {
            match source {
                Source::Input(i) => input[i as usize],
                Source::Temp(i) => temps[i as usize],
                Source::Constant(v) => v as f32,
            }
        };
        for op in &self.operations {
            match *op {
                Operation::Add { dst, a, b } => {
                    temps[dst as usize] = read(a, &temps) + read(b, &temps)
                }
                Operation::Sub { dst, a, b } => {
                    temps[dst as usize] = read(a, &temps) - read(b, &temps)
                }
                Operation::Scale { dst, a, scale } => {
                    temps[dst as usize] = scale as f32 * read(a, &temps)
                }
                Operation::ScaleAdd { dst, a, scale, b } => {
                    temps[dst as usize] = scale as f32 * read(a, &temps) + read(b, &temps)
                }
            }
        }
        for (dst, &source) in output.iter_mut().zip(&self.outputs) {
            *dst = read(source, &temps);
        }
        Ok(())
    }
}
