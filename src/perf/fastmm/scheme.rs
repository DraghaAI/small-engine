//! Scheme operators for the FastMM paper (arXiv:2611.38484, Eq. 1).
//!
//! A scheme is represented by three linear straight-line programs `L`, `R`, and
//! `P`: `vec(AB) = P((L vec(A)) ∘ (R vec(B)))`. The bundled programs are small
//! Apache-2.0 data files in `schemes/`; see their headers for source attribution.

use super::slp::{Operation, Source, StraightLineProgram};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Scheme identifiers. The stable discriminants are indices into metadata arrays.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemeId {
    /// DPS's accurate `<2×2×2:7>` point in `Q(sqrt(3))`.
    Sw = 0,
    /// Reserved for DPS's `<4×4×4:48>` point. Its artifact is not bundled yet;
    /// the planner must not advertise or execute the previous rank-7 placeholder.
    D48 = 1,
    /// DPS's accurate `<3×3×6:40>` orientation.
    R336 = 2,
    /// DPS's accurate `<3×6×3:40>` orientation.
    R363 = 3,
    /// DPS's accurate `<6×3×3:40>` orientation.
    R633 = 4,
}

impl SchemeId {
    /// Stable array index for this scheme.
    pub const fn index(self) -> usize {
        self as usize
    }
}

const ALL_SCHEME_IDS: [SchemeId; 4] =
    [SchemeId::Sw, SchemeId::R336, SchemeId::R363, SchemeId::R633];

/// One bilinear matrix multiplication scheme and its paper metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scheme {
    /// Stable identifier.
    pub id: SchemeId,
    /// Human-readable paper label.
    pub name: &'static str,
    /// Block-grid dimensions `(g1, g2, g3)`.
    pub grid: (usize, usize, usize),
    /// Number of rank-one products.
    pub rank: usize,
    /// Computed product-error amplification ratio from `L`, `R`, and `P`.
    pub amp: f64,
    /// Computed worst-output participation number from `L`, `R`, and `P`.
    pub participation: f64,
    /// Computed worst-output DPS `gamma_(infinity,2)` growth factor.
    pub gamma_inf2: f64,
    /// Fused level traffic in words per `n²`, as reported by the paper's model.
    pub traffic_per_n2: f64,
    /// Paper stream counts for the fused `L`, `R`, and `P` passes.
    pub streams: (u8, u8, u8),
    /// Linear map from A's `g1*g2` blocks to `rank` left factors.
    pub l: StraightLineProgram,
    /// Linear map from B's `g2*g3` blocks to `rank` right factors.
    pub r: StraightLineProgram,
    /// Linear map from `rank` products to C's `g1*g3` blocks.
    pub p: StraightLineProgram,
    /// Level-local rounding error is hardware/precision dependent and requires
    /// calibration; the scheme data alone does not determine it.
    pub measured_level_error: Option<f64>,
}

/// The scheme-derived error invariants used by the paper's plan error model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchemeErrorInvariants {
    /// Root-sum-square product error relative to the classical block GEMM.
    pub amp: f64,
    /// Effective number of products averaged in the worst output.
    pub participation: f64,
    /// Worst-case `gamma_(infinity,2)` growth from DPS's bound.
    pub gamma_inf2: f64,
}

static SCHEMES: OnceLock<[Scheme; 4]> = OnceLock::new();

/// All supported schemes, in discriminant/index order.
pub fn all_schemes() -> &'static [SchemeId] {
    &ALL_SCHEME_IDS
}

/// Return the immutable descriptor for `id`.
pub fn scheme(id: SchemeId) -> &'static Scheme {
    try_scheme(id)
        .unwrap_or_else(|| panic!("FastMM scheme {id:?} has no verified bundled artifact"))
}

/// Return a descriptor only when its dimensions, rank, and artifact have been
/// verified. `D48` is reserved but intentionally unavailable.
pub fn try_scheme(id: SchemeId) -> Option<&'static Scheme> {
    let index = match id {
        SchemeId::Sw => 0,
        SchemeId::R336 => 1,
        SchemeId::R363 => 2,
        SchemeId::R633 => 3,
        SchemeId::D48 => return None,
    };
    SCHEMES.get_or_init(build_schemes).get(index)
}

/// Recompute a scheme's error invariants from its SLP matrices.
pub fn scheme_error_invariants(id: SchemeId) -> SchemeErrorInvariants {
    let descriptor = scheme(id);
    let (left, right, output) = matrices_f64(
        &descriptor.l,
        &descriptor.r,
        &descriptor.p,
        descriptor.grid,
        descriptor.rank,
    )
    .expect("built-in FastMM scheme matrices are valid");
    compute_error_invariants(&left, &right, &output, descriptor.grid.1)
        .expect("built-in FastMM scheme invariants are defined")
}

/// Verify Eq. 1 exactly over `Q` or `Q(sqrt(3))` using the stored SLP matrices.
///
/// No matrix product or inference kernel is executed. The verifier symbolically
/// evaluates the small scalar programs on basis vectors, then checks every
/// coefficient of the bilinear tensor against the classical block product.
pub fn verify_scheme_tensor_identity(id: SchemeId) -> Result<(), String> {
    let descriptor = scheme(id);
    let (left, right, output) = matrices_exact(
        &descriptor.l,
        &descriptor.r,
        &descriptor.p,
        descriptor.grid,
        descriptor.rank,
    )?;
    let (g1, g2, g3) = descriptor.grid;

    for c_row in 0..g1 {
        for c_col in 0..g3 {
            let c_index = c_row * g3 + c_col;
            for a_row in 0..g1 {
                for a_inner in 0..g2 {
                    let a_index = a_row * g2 + a_inner;
                    for b_inner in 0..g2 {
                        for b_col in 0..g3 {
                            let b_index = b_inner * g3 + b_col;
                            let mut coefficient = Exact::ZERO;
                            for product in 0..descriptor.rank {
                                let term = output[c_index][product]
                                    .checked_mul(left[product][a_index])?
                                    .checked_mul(right[product][b_index])?;
                                coefficient = coefficient.checked_add(term)?;
                            }
                            let expected = if a_row == c_row && b_col == c_col && a_inner == b_inner
                            {
                                Exact::ONE
                            } else {
                                Exact::ZERO
                            };
                            if coefficient != expected {
                                return Err(format!(
                                    "{id:?} tensor mismatch at C[{c_row},{c_col}], A[{a_row},{a_inner}], B[{b_inner},{b_col}]"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Verify Eq. 1 for every bundled scheme using exact scalar arithmetic.
pub fn verify_all_scheme_tensor_identities() -> Result<(), String> {
    for &id in all_schemes() {
        verify_scheme_tensor_identity(id)?;
    }
    Ok(())
}

fn build_schemes() -> [Scheme; 4] {
    [
        build_scheme(
            SchemeId::Sw,
            "SW",
            (2, 2, 2),
            7,
            (11, 11, 11),
            include_str!("schemes/sw_L.slp"),
            include_str!("schemes/sw_R.slp"),
            include_str!("schemes/sw_P.slp"),
            (1.870_828_693_386_970_7, 3.184_541_321_208_88),
        ),
        build_scheme(
            SchemeId::R336,
            "R336",
            (3, 3, 6),
            40,
            (49, 58, 58),
            include_str!("schemes/r336_L.slp"),
            include_str!("schemes/r336_R.slp"),
            include_str!("schemes/r336_P.slp"),
            (2.362_907_813_126_304, 23.487_246_566_383_256),
        ),
        build_scheme(
            SchemeId::R363,
            "R363",
            (3, 6, 3),
            40,
            (58, 58, 49),
            include_str!("schemes/r363_L.slp"),
            include_str!("schemes/r363_R.slp"),
            include_str!("schemes/r363_P.slp"),
            (2.549_509_756_796_392_2, 27.691_913_804_139_11),
        ),
        build_scheme(
            SchemeId::R633,
            "R633",
            (6, 3, 3),
            40,
            (58, 49, 58),
            include_str!("schemes/r633_L.slp"),
            include_str!("schemes/r633_R.slp"),
            include_str!("schemes/r633_P.slp"),
            (2.362_907_813_126_304, 23.487_246_566_383_256),
        ),
    ]
}

/// Export a scalar program as a dense row-major `f32` coefficient matrix.
/// CUDA transform kernels consume the same verified scheme data as the algebra.
/// Content hash of all advertised scheme source programs. A D48 reservation
/// cannot silently affect a calibration: the advertised list itself is included.
pub fn scheme_fingerprint() -> Result<u64, String> {
    let mut bytes = Vec::new();
    for &id in all_schemes() {
        let descriptor = scheme(id);
        bytes.extend_from_slice(
            &serde_json::to_vec(&(
                id,
                descriptor.grid,
                descriptor.rank,
                &descriptor.l,
                &descriptor.r,
                &descriptor.p,
            ))
            .map_err(|error| error.to_string())?,
        );
    }
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(hash)
}

pub fn dense_transform_coefficients(program: &StraightLineProgram) -> Result<Vec<f32>, String> {
    program.validate()?;
    let inputs = program.input_count();
    let mut matrix = vec![0.0f32; program.output_count() * inputs];
    for input in 0..inputs {
        let mut basis = vec![0.0f32; inputs];
        basis[input] = 1.0;
        let mut values = vec![0.0f32; program.output_count()];
        program.evaluate(&basis, &mut values)?;
        for (output, value) in values.into_iter().enumerate() {
            matrix[output * inputs + input] = value;
        }
    }
    Ok(matrix)
}

fn build_scheme(
    id: SchemeId,
    name: &'static str,
    grid: (usize, usize, usize),
    rank: usize,
    streams: (u8, u8, u8),
    left_text: &str,
    right_text: &str,
    output_text: &str,
    published_invariants: (f64, f64),
) -> Scheme {
    let l = parse_slp(left_text, grid.0 * grid.1, rank)
        .unwrap_or_else(|error| panic!("invalid {id:?} L program: {error}"));
    let r = parse_slp(right_text, grid.1 * grid.2, rank)
        .unwrap_or_else(|error| panic!("invalid {id:?} R program: {error}"));
    let p = parse_slp(output_text, rank, grid.0 * grid.2)
        .unwrap_or_else(|error| panic!("invalid {id:?} P program: {error}"));
    let (left, right, output) = matrices_f64(&l, &r, &p, grid, rank)
        .unwrap_or_else(|error| panic!("invalid {id:?} factor matrices: {error}"));
    let invariants = compute_error_invariants(&left, &right, &output, grid.1)
        .unwrap_or_else(|error| panic!("invalid {id:?} error invariants: {error}"));
    assert_close(invariants.amp, published_invariants.0, "amplification", id);
    assert_close(
        invariants.participation,
        published_invariants.1,
        "participation number",
        id,
    );

    Scheme {
        id,
        name,
        grid,
        rank,
        amp: invariants.amp,
        participation: invariants.participation,
        gamma_inf2: invariants.gamma_inf2,
        traffic_per_n2: fused_traffic(grid, rank),
        streams,
        l,
        r,
        p,
        measured_level_error: None,
    }
}

fn assert_close(actual: f64, expected: f64, label: &str, id: SchemeId) {
    assert!(
        (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
        "{id:?} computed {label} {actual}, expected paper value {expected}"
    );
}

fn fused_traffic(grid: (usize, usize, usize), rank: usize) -> f64 {
    let (g1, g2, g3) = grid;
    (g1 * g2 + rank) as f64 / (g1 * g2) as f64
        + (g2 * g3 + rank) as f64 / (g2 * g3) as f64
        + (g1 * g3 + rank) as f64 / (g1 * g3) as f64
}

fn parse_slp(text: &str, inputs: usize, outputs: usize) -> Result<StraightLineProgram, String> {
    let inputs = u16::try_from(inputs).map_err(|_| "too many SLP inputs".to_owned())?;
    let mut symbols = HashMap::<String, Source>::new();
    let mut operations = Vec::new();
    let mut temporaries = 0u16;
    let mut named_outputs = vec![None; outputs];

    for (line_number, raw_line) in text.lines().enumerate() {
        let line = raw_line
            .trim_start_matches('\u{feff}')
            .split('#')
            .next()
            .unwrap_or_default()
            .trim();
        if line.is_empty() {
            continue;
        }
        let line = line.strip_suffix(';').unwrap_or(line).trim();
        let Some((destination, expression)) = line.split_once(":=") else {
            return Err(format!("line {} has no `:=`", line_number + 1));
        };
        let destination = destination.trim();
        if destination.is_empty() || expression.trim().is_empty() {
            return Err(format!("line {} has an empty assignment", line_number + 1));
        }
        if symbols.contains_key(destination) {
            return Err(format!("line {} redefines {destination}", line_number + 1));
        }

        let mut parser = ExpressionParser {
            text: expression,
            position: 0,
            inputs,
            symbols: &symbols,
            operations: &mut operations,
            temporaries: &mut temporaries,
        };
        let value = parser.parse_expression()?;
        parser.skip_whitespace();
        if parser.position != parser.text.len() {
            return Err(format!(
                "line {} has unexpected text `{}`",
                line_number + 1,
                &parser.text[parser.position..]
            ));
        }
        symbols.insert(destination.to_owned(), value);
        if let Some(index) = destination
            .strip_prefix('o')
            .and_then(|suffix| suffix.parse::<usize>().ok())
        {
            let slot = named_outputs.get_mut(index).ok_or_else(|| {
                format!("line {} output index {index} out of range", line_number + 1)
            })?;
            if slot.replace(value).is_some() {
                return Err(format!(
                    "line {} duplicates output {index}",
                    line_number + 1
                ));
            }
        }
    }

    let outputs = named_outputs
        .into_iter()
        .enumerate()
        .map(|(index, source)| source.ok_or_else(|| format!("missing output o{index}")))
        .collect::<Result<Vec<_>, _>>()?;
    let program = StraightLineProgram {
        inputs,
        temporaries,
        operations,
        outputs,
    };
    program.validate()?;
    Ok(program)
}

struct ExpressionParser<'a, 'b> {
    text: &'a str,
    position: usize,
    inputs: u16,
    symbols: &'b HashMap<String, Source>,
    operations: &'b mut Vec<Operation>,
    temporaries: &'b mut u16,
}

impl ExpressionParser<'_, '_> {
    fn parse_expression(&mut self) -> Result<Source, String> {
        let mut value = self.parse_product()?;
        loop {
            self.skip_whitespace();
            match self.peek_char() {
                Some('+') => {
                    self.position += 1;
                    let rhs = self.parse_product()?;
                    value = self.add(value, rhs)?;
                }
                Some('-') => {
                    self.position += 1;
                    let rhs = self.parse_product()?;
                    value = self.subtract(value, rhs)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn parse_product(&mut self) -> Result<Source, String> {
        let mut value = self.parse_unary()?;
        loop {
            self.skip_whitespace();
            match self.peek_char() {
                Some('*') => {
                    self.position += 1;
                    let rhs = self.parse_unary()?;
                    value = self.multiply(value, rhs)?;
                }
                Some('/') => {
                    self.position += 1;
                    let rhs = self.parse_unary()?;
                    let Source::Constant(denominator) = rhs else {
                        return Err("SLP division must be by a constant".into());
                    };
                    if denominator == 0.0 {
                        return Err("SLP division by zero".into());
                    }
                    value = self.scale(value, 1.0 / denominator)?;
                }
                _ => return Ok(value),
            }
        }
    }

    fn parse_unary(&mut self) -> Result<Source, String> {
        self.skip_whitespace();
        match self.peek_char() {
            Some('+') => {
                self.position += 1;
                self.parse_unary()
            }
            Some('-') => {
                self.position += 1;
                let value = self.parse_unary()?;
                match value {
                    Source::Constant(value) => Ok(Source::Constant(-value)),
                    _ => self.scale(value, -1.0),
                }
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Source, String> {
        self.skip_whitespace();
        match self.peek_char() {
            Some('(') => {
                self.position += 1;
                let value = self.parse_expression()?;
                self.skip_whitespace();
                if self.peek_char() != Some(')') {
                    return Err("unclosed SLP parenthesis".into());
                }
                self.position += 1;
                Ok(value)
            }
            Some(ch) if ch.is_ascii_digit() || ch == '.' => self.parse_number(),
            Some(ch) if ch.is_ascii_alphabetic() || ch == '_' => self.parse_identifier(),
            Some(ch) => Err(format!("unexpected SLP character `{ch}`")),
            None => Err("unexpected end of SLP expression".into()),
        }
    }

    fn parse_number(&mut self) -> Result<Source, String> {
        let start = self.position;
        let mut saw_digit = false;
        while self.peek_char().is_some_and(|ch| ch.is_ascii_digit()) {
            self.position += self.peek_char().map_or(0, char::len_utf8);
            saw_digit = true;
        }
        if self.peek_char() == Some('.') {
            self.position += 1;
            while self.peek_char().is_some_and(|ch| ch.is_ascii_digit()) {
                self.position += self.peek_char().map_or(0, char::len_utf8);
                saw_digit = true;
            }
        }
        if !saw_digit {
            return Err("invalid SLP numeric literal".into());
        }
        if matches!(self.peek_char(), Some('e' | 'E')) {
            self.position += 1;
            if matches!(self.peek_char(), Some('+' | '-')) {
                self.position += 1;
            }
            let exponent_start = self.position;
            while self.peek_char().is_some_and(|ch| ch.is_ascii_digit()) {
                self.position += self.peek_char().map_or(0, char::len_utf8);
            }
            if exponent_start == self.position {
                return Err("invalid SLP exponent".into());
            }
        }
        let value = self.text[start..self.position]
            .parse::<f64>()
            .map_err(|error| format!("invalid SLP number: {error}"))?;
        if !value.is_finite() {
            return Err("SLP constants must be finite".into());
        }
        Ok(Source::Constant(value))
    }

    fn parse_identifier(&mut self) -> Result<Source, String> {
        let start = self.position;
        while self
            .peek_char()
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            self.position += self.peek_char().map_or(0, char::len_utf8);
        }
        let identifier = &self.text[start..self.position];
        if let Some(index) = identifier
            .strip_prefix('i')
            .and_then(|suffix| suffix.parse::<u16>().ok())
        {
            if index >= self.inputs {
                return Err(format!("SLP input i{index} is out of range"));
            }
            return Ok(Source::Input(index));
        }
        self.symbols
            .get(identifier)
            .copied()
            .ok_or_else(|| format!("undefined SLP symbol `{identifier}`"))
    }

    fn add(&mut self, a: Source, b: Source) -> Result<Source, String> {
        if let (Source::Constant(a), Source::Constant(b)) = (a, b) {
            return Ok(Source::Constant(a + b));
        }
        if a == Source::Constant(0.0) {
            return Ok(b);
        }
        if b == Source::Constant(0.0) {
            return Ok(a);
        }
        let dst = self.allocate_temporary()?;
        self.operations.push(Operation::Add { dst, a, b });
        Ok(Source::Temp(dst))
    }

    fn subtract(&mut self, a: Source, b: Source) -> Result<Source, String> {
        if let (Source::Constant(a), Source::Constant(b)) = (a, b) {
            return Ok(Source::Constant(a - b));
        }
        if b == Source::Constant(0.0) {
            return Ok(a);
        }
        let dst = self.allocate_temporary()?;
        self.operations.push(Operation::Sub { dst, a, b });
        Ok(Source::Temp(dst))
    }

    fn multiply(&mut self, a: Source, b: Source) -> Result<Source, String> {
        match (a, b) {
            (Source::Constant(a), Source::Constant(b)) => Ok(Source::Constant(a * b)),
            (Source::Constant(scale), value) | (value, Source::Constant(scale)) => {
                self.scale(value, scale)
            }
            _ => Err("SLP multiplication must have a constant operand".into()),
        }
    }

    fn scale(&mut self, value: Source, scale: f64) -> Result<Source, String> {
        if let Source::Constant(value) = value {
            return Ok(Source::Constant(value * scale));
        }
        if scale == 0.0 {
            return Ok(Source::Constant(0.0));
        }
        if scale == 1.0 {
            return Ok(value);
        }
        let dst = self.allocate_temporary()?;
        self.operations.push(Operation::Scale {
            dst,
            a: value,
            scale,
        });
        Ok(Source::Temp(dst))
    }

    fn allocate_temporary(&mut self) -> Result<u16, String> {
        let index = *self.temporaries;
        *self.temporaries = index
            .checked_add(1)
            .ok_or_else(|| "too many SLP temporaries".to_owned())?;
        Ok(index)
    }

    fn skip_whitespace(&mut self) {
        while self.peek_char().is_some_and(char::is_whitespace) {
            self.position += self.peek_char().map_or(0, char::len_utf8);
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.text[self.position..].chars().next()
    }
}

fn matrices_f64(
    l: &StraightLineProgram,
    r: &StraightLineProgram,
    p: &StraightLineProgram,
    grid: (usize, usize, usize),
    rank: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
    let left = coefficient_matrix_f64(l)?;
    let right = coefficient_matrix_f64(r)?;
    let output = coefficient_matrix_f64(p)?;
    validate_matrix_shapes(&left, &right, &output, grid, rank)?;
    Ok((left, right, output))
}

fn matrices_exact(
    l: &StraightLineProgram,
    r: &StraightLineProgram,
    p: &StraightLineProgram,
    grid: (usize, usize, usize),
    rank: usize,
) -> Result<(Vec<Vec<Exact>>, Vec<Vec<Exact>>, Vec<Vec<Exact>>), String> {
    let left = coefficient_matrix_exact(l)?;
    let right = coefficient_matrix_exact(r)?;
    let output = coefficient_matrix_exact(p)?;
    validate_matrix_shapes(&left, &right, &output, grid, rank)?;
    Ok((left, right, output))
}

fn validate_matrix_shapes<T>(
    left: &[Vec<T>],
    right: &[Vec<T>],
    output: &[Vec<T>],
    grid: (usize, usize, usize),
    rank: usize,
) -> Result<(), String> {
    let (g1, g2, g3) = grid;
    if left.len() != rank
        || left.iter().any(|row| row.len() != g1 * g2)
        || right.len() != rank
        || right.iter().any(|row| row.len() != g2 * g3)
        || output.len() != g1 * g3
        || output.iter().any(|row| row.len() != rank)
    {
        return Err(format!(
            "factor matrix shape mismatch for grid {grid:?} and rank {rank}"
        ));
    }
    Ok(())
}

fn coefficient_matrix_f64(program: &StraightLineProgram) -> Result<Vec<Vec<f64>>, String> {
    let forms = evaluate_linear_forms_f64(program)?;
    forms
        .into_iter()
        .map(|form| {
            if form[program.input_count()] != 0.0 {
                return Err("scheme factor program has an affine constant".into());
            }
            Ok(form[..program.input_count()].to_vec())
        })
        .collect()
}

fn evaluate_linear_forms_f64(program: &StraightLineProgram) -> Result<Vec<Vec<f64>>, String> {
    let width = program.input_count() + 1;
    let mut temporaries = vec![vec![0.0; width]; program.temporaries as usize];
    for operation in &program.operations {
        let value = match *operation {
            Operation::Add { a, b, .. } => add_forms_f64(
                &read_form_f64(a, program, &temporaries)?,
                &read_form_f64(b, program, &temporaries)?,
                1.0,
            ),
            Operation::Sub { a, b, .. } => add_forms_f64(
                &read_form_f64(a, program, &temporaries)?,
                &read_form_f64(b, program, &temporaries)?,
                -1.0,
            ),
            Operation::Scale { a, scale, .. } => read_form_f64(a, program, &temporaries)?
                .into_iter()
                .map(|coefficient| coefficient * scale)
                .collect(),
            Operation::ScaleAdd { a, scale, b, .. } => add_forms_f64(
                &read_form_f64(a, program, &temporaries)?
                    .into_iter()
                    .map(|coefficient| coefficient * scale)
                    .collect::<Vec<_>>(),
                &read_form_f64(b, program, &temporaries)?,
                1.0,
            ),
        };
        let dst = match *operation {
            Operation::Add { dst, .. }
            | Operation::Sub { dst, .. }
            | Operation::Scale { dst, .. }
            | Operation::ScaleAdd { dst, .. } => dst,
        } as usize;
        temporaries[dst] = value;
    }
    program
        .outputs
        .iter()
        .map(|&source| read_form_f64(source, program, &temporaries))
        .collect()
}

fn read_form_f64(
    source: Source,
    program: &StraightLineProgram,
    temporaries: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    let mut form = vec![0.0; program.input_count() + 1];
    match source {
        Source::Input(index) => form[index as usize] = 1.0,
        Source::Temp(index) => {
            form.copy_from_slice(&temporaries[index as usize]);
        }
        Source::Constant(value) => form[program.input_count()] = value,
    }
    Ok(form)
}

fn add_forms_f64(a: &[f64], b: &[f64], sign: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| a + sign * b).collect()
}

fn coefficient_matrix_exact(program: &StraightLineProgram) -> Result<Vec<Vec<Exact>>, String> {
    let forms = evaluate_linear_forms_exact(program)?;
    forms
        .into_iter()
        .map(|form| {
            if !form.constant.is_zero() {
                return Err("scheme factor program has an affine constant".into());
            }
            Ok(form.coefficients)
        })
        .collect()
}

fn evaluate_linear_forms_exact(
    program: &StraightLineProgram,
) -> Result<Vec<ExactLinearForm>, String> {
    let width = program.input_count();
    let mut temporaries = vec![ExactLinearForm::zero(width); program.temporaries as usize];
    for operation in &program.operations {
        let value = match *operation {
            Operation::Add { a, b, .. } => read_form_exact(a, program, &temporaries)?
                .checked_add(read_form_exact(b, program, &temporaries)?)?,
            Operation::Sub { a, b, .. } => read_form_exact(a, program, &temporaries)?
                .checked_sub(read_form_exact(b, program, &temporaries)?)?,
            Operation::Scale { a, scale, .. } => {
                read_form_exact(a, program, &temporaries)?.checked_scale(scale)?
            }
            Operation::ScaleAdd { a, scale, b, .. } => read_form_exact(a, program, &temporaries)?
                .checked_scale(scale)?
                .checked_add(read_form_exact(b, program, &temporaries)?)?,
        };
        let dst = match *operation {
            Operation::Add { dst, .. }
            | Operation::Sub { dst, .. }
            | Operation::Scale { dst, .. }
            | Operation::ScaleAdd { dst, .. } => dst,
        } as usize;
        temporaries[dst] = value;
    }
    program
        .outputs
        .iter()
        .map(|&source| read_form_exact(source, program, &temporaries))
        .collect()
}

fn read_form_exact(
    source: Source,
    program: &StraightLineProgram,
    temporaries: &[ExactLinearForm],
) -> Result<ExactLinearForm, String> {
    match source {
        Source::Input(index) => Ok(ExactLinearForm::input(
            program.input_count(),
            index as usize,
        )),
        Source::Temp(index) => Ok(temporaries[index as usize].clone()),
        Source::Constant(value) => Ok(ExactLinearForm::constant(
            program.input_count(),
            exact(value)?,
        )),
    }
}

fn compute_error_invariants(
    left: &[Vec<f64>],
    right: &[Vec<f64>],
    output: &[Vec<f64>],
    inner_grid: usize,
) -> Result<SchemeErrorInvariants, String> {
    if inner_grid == 0 || left.is_empty() || right.len() != left.len() {
        return Err("cannot compute invariants for empty or mismatched factors".into());
    }
    let left_norm_squared = left
        .iter()
        .map(|row| row.iter().map(|value| value * value).sum::<f64>())
        .collect::<Vec<_>>();
    let right_norm_squared = right
        .iter()
        .map(|row| row.iter().map(|value| value * value).sum::<f64>())
        .collect::<Vec<_>>();
    let mut best_amp: f64 = -1.0;
    let mut best_participation: f64 = 0.0;
    let mut worst_gamma: f64 = 0.0;
    for row in output {
        if row.len() != left.len() {
            return Err("output factor matrix rank mismatch".into());
        }
        let weights = row
            .iter()
            .enumerate()
            .map(|(product, coefficient)| {
                coefficient * coefficient * left_norm_squared[product] * right_norm_squared[product]
            })
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f64>();
        let sum_squares = weights.iter().map(|weight| weight * weight).sum::<f64>();
        let amp = (sum / inner_grid as f64).sqrt();
        let participation = if sum_squares == 0.0 {
            0.0
        } else {
            sum * sum / sum_squares
        };
        let gamma = row
            .iter()
            .enumerate()
            .map(|(product, coefficient)| {
                coefficient.abs()
                    * left_norm_squared[product].sqrt()
                    * right_norm_squared[product].sqrt()
            })
            .sum::<f64>();
        if amp > best_amp || (amp == best_amp && participation > best_participation) {
            best_amp = amp;
            best_participation = participation;
        }
        worst_gamma = worst_gamma.max(gamma);
    }
    if !best_amp.is_finite() || !best_participation.is_finite() || !worst_gamma.is_finite() {
        return Err("computed non-finite FastMM error invariant".into());
    }
    Ok(SchemeErrorInvariants {
        amp: best_amp,
        participation: best_participation,
        gamma_inf2: worst_gamma,
    })
}

#[derive(Clone, Debug)]
struct ExactLinearForm {
    coefficients: Vec<Exact>,
    constant: Exact,
}

impl ExactLinearForm {
    fn zero(width: usize) -> Self {
        Self {
            coefficients: vec![Exact::ZERO; width],
            constant: Exact::ZERO,
        }
    }

    fn input(width: usize, index: usize) -> Self {
        let mut form = Self::zero(width);
        form.coefficients[index] = Exact::ONE;
        form
    }

    fn constant(width: usize, value: Exact) -> Self {
        Self {
            coefficients: vec![Exact::ZERO; width],
            constant: value,
        }
    }

    fn checked_add(self, rhs: Self) -> Result<Self, String> {
        let coefficients = self
            .coefficients
            .into_iter()
            .zip(rhs.coefficients)
            .map(|(a, b)| a.checked_add(b))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            coefficients,
            constant: self.constant.checked_add(rhs.constant)?,
        })
    }

    fn checked_sub(self, rhs: Self) -> Result<Self, String> {
        let coefficients = self
            .coefficients
            .into_iter()
            .zip(rhs.coefficients)
            .map(|(a, b)| a.checked_sub(b))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            coefficients,
            constant: self.constant.checked_sub(rhs.constant)?,
        })
    }

    fn checked_scale(self, scale: f64) -> Result<Self, String> {
        let scale = exact(scale)?;
        Ok(Self {
            coefficients: self
                .coefficients
                .into_iter()
                .map(|value| value.checked_mul(scale))
                .collect::<Result<Vec<_>, _>>()?,
            constant: self.constant.checked_mul(scale)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Exact {
    rational: Rational,
    sqrt3: Rational,
}

impl Exact {
    const ZERO: Self = Self {
        rational: Rational::ZERO,
        sqrt3: Rational::ZERO,
    };
    const ONE: Self = Self {
        rational: Rational::ONE,
        sqrt3: Rational::ZERO,
    };

    fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    fn checked_add(self, rhs: Self) -> Result<Self, String> {
        Ok(Self {
            rational: self.rational.checked_add(rhs.rational)?,
            sqrt3: self.sqrt3.checked_add(rhs.sqrt3)?,
        })
    }

    fn checked_sub(self, rhs: Self) -> Result<Self, String> {
        Ok(Self {
            rational: self.rational.checked_sub(rhs.rational)?,
            sqrt3: self.sqrt3.checked_sub(rhs.sqrt3)?,
        })
    }

    fn checked_mul(self, rhs: Self) -> Result<Self, String> {
        let rational = self.rational.checked_mul(rhs.rational)?.checked_add(
            self.sqrt3
                .checked_mul(rhs.sqrt3)?
                .checked_mul(Rational::new(3, 1)?)?,
        )?;
        let sqrt3 = self
            .rational
            .checked_mul(rhs.sqrt3)?
            .checked_add(self.sqrt3.checked_mul(rhs.rational)?)?;
        Ok(Self { rational, sqrt3 })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };
    const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    fn new(numerator: i128, denominator: i128) -> Result<Self, String> {
        if denominator == 0 {
            return Err("zero denominator in exact scheme coefficient".into());
        }
        let (numerator, denominator) = if denominator < 0 {
            (
                numerator
                    .checked_neg()
                    .ok_or_else(|| "exact coefficient overflow".to_owned())?,
                denominator
                    .checked_neg()
                    .ok_or_else(|| "exact coefficient overflow".to_owned())?,
            )
        } else {
            (numerator, denominator)
        };
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128) as i128;
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    fn checked_add(self, rhs: Self) -> Result<Self, String> {
        let common = gcd(self.denominator as u128, rhs.denominator as u128) as i128;
        let left_factor = rhs.denominator / common;
        let right_factor = self.denominator / common;
        let numerator = self
            .numerator
            .checked_mul(left_factor)
            .and_then(|value| {
                rhs.numerator
                    .checked_mul(right_factor)
                    .and_then(|other| value.checked_add(other))
            })
            .ok_or_else(|| "exact coefficient overflow".to_owned())?;
        let denominator = self
            .denominator
            .checked_mul(left_factor)
            .ok_or_else(|| "exact coefficient overflow".to_owned())?;
        Self::new(numerator, denominator)
    }

    fn checked_sub(self, rhs: Self) -> Result<Self, String> {
        self.checked_add(Self {
            numerator: rhs
                .numerator
                .checked_neg()
                .ok_or_else(|| "exact coefficient overflow".to_owned())?,
            denominator: rhs.denominator,
        })
    }

    fn checked_mul(self, rhs: Self) -> Result<Self, String> {
        let left_cancel = gcd(self.numerator.unsigned_abs(), rhs.denominator as u128) as i128;
        let right_cancel = gcd(rhs.numerator.unsigned_abs(), self.denominator as u128) as i128;
        let numerator = (self.numerator / left_cancel)
            .checked_mul(rhs.numerator / right_cancel)
            .ok_or_else(|| "exact coefficient overflow".to_owned())?;
        let denominator = (self.denominator / right_cancel)
            .checked_mul(rhs.denominator / left_cancel)
            .ok_or_else(|| "exact coefficient overflow".to_owned())?;
        Self::new(numerator, denominator)
    }

    fn to_f64(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

fn exact(value: f64) -> Result<Exact, String> {
    if !value.is_finite() {
        return Err("non-finite exact scheme coefficient".into());
    }
    let q_sqrt3_coefficients = [
        (0.866_025_403_784_438_6_f64, 1, 2),
        (0.288_675_134_594_812_87_f64, 1, 6),
        (0.577_350_269_189_625_7_f64, 1, 3),
        (1.154_700_538_379_251_5_f64, 2, 3),
    ];
    if let Some((_, numerator, denominator)) = q_sqrt3_coefficients
        .iter()
        .find(|(constant, _, _)| value.to_bits() == constant.to_bits())
    {
        return Ok(Exact {
            rational: Rational::ZERO,
            sqrt3: Rational::new(*numerator, *denominator)?,
        });
    }
    for denominator in 1..=4096i128 {
        let scaled = value * denominator as f64;
        if !scaled.is_finite() || scaled.abs() > i128::MAX as f64 {
            continue;
        }
        let numerator = scaled.round() as i128;
        let candidate = Rational::new(numerator, denominator)?;
        let error = (candidate.to_f64() - value).abs();
        if error <= 8.0 * f64::EPSILON * value.abs().max(1.0) {
            return Ok(Exact {
                rational: candidate,
                sqrt3: Rational::ZERO,
            });
        }
    }
    Err(format!(
        "coefficient {value:?} is not a supported rational or Q(sqrt(3)) value"
    ))
}
