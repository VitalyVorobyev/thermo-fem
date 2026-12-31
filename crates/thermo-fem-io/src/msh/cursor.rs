//! Reads numbers and lines, keeping track of the position for error messages.

use super::{Location, MshError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Encoding {
    Ascii,
    LittleEndian,
    BigEndian,
}

pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
    /// Start of the line last returned by `line`.
    line_start: usize,
    /// Start of the number read last.
    value_start: usize,
    pub encoding: Encoding,
    /// Current section, for error messages.
    pub section: String,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            position: 0,
            line_start: 0,
            value_start: 0,
            encoding: Encoding::Ascii,
            section: "MeshFormat".into(),
        }
    }

    /// Error at the current position.
    pub fn error(&self, problem: impl Into<String>) -> MshError {
        self.error_at(self.position, problem)
    }

    /// Error in the line last returned by `line`.
    pub fn line_error(&self, problem: impl Into<String>) -> MshError {
        self.error_at(self.line_start, problem)
    }

    /// Error in the number read last.
    pub fn value_error(&self, problem: impl Into<String>) -> MshError {
        self.error_at(self.value_start, problem)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn error_at(&self, position: usize, problem: impl Into<String>) -> MshError {
        let location = match self.encoding {
            Encoding::Ascii => {
                Location::Line(1 + self.bytes[..position].iter().filter(|&&b| b == b'\n').count())
            }
            _ => Location::Byte(position),
        };
        MshError::Malformed { location, section: self.section.clone(), problem: problem.into() }
    }

    fn rest(&self) -> &'a [u8] {
        &self.bytes[self.position..]
    }

    pub fn skip_whitespace(&mut self) {
        self.position += self.rest().iter().take_while(|b| b.is_ascii_whitespace()).count();
    }

    pub fn at_end(&self) -> bool {
        self.position == self.bytes.len()
    }

    /// The rest of the current line without surrounding white space.
    pub fn line(&mut self) -> Result<&'a str, MshError> {
        self.line_start = self.position;
        let rest = self.rest();
        let length = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
        let text = std::str::from_utf8(&rest[..length]).map_err(|_| self.error("text is not UTF-8"))?;
        self.position += (length + 1).min(rest.len());
        Ok(text.trim())
    }

    /// Moves behind the end marker of the current section, wherever it is.
    pub fn skip_section(&mut self) -> Result<(), MshError> {
        let marker = format!("$End{}", self.section);
        let found = self.rest().windows(marker.len()).position(|w| w == marker.as_bytes());
        self.position += found.ok_or_else(|| self.line_error(format!("{marker} is missing")))? + marker.len();
        Ok(())
    }

    /// Reads the end marker of the current section.
    pub fn end_section(&mut self) -> Result<(), MshError> {
        self.skip_whitespace();
        let marker = format!("$End{}", self.section);
        if !self.rest().starts_with(marker.as_bytes()) {
            return Err(self.error(format!("expected {marker}")));
        }
        self.position += marker.len();
        Ok(())
    }

    /// Starts a record, which is one line of an ASCII file.
    pub fn begin_record(&mut self) {
        if self.encoding == Encoding::Ascii {
            self.skip_whitespace();
        }
    }

    pub fn end_record(&mut self) -> Result<(), MshError> {
        if self.encoding != Encoding::Ascii {
            return Ok(());
        }
        match self.token() {
            None => Ok(()),
            Some(extra) => {
                let problem =
                    format!("unexpected `{}` at the end of the line", String::from_utf8_lossy(extra));
                Err(self.error(problem))
            }
        }
    }

    /// Next word on the current line.
    fn token(&mut self) -> Option<&'a [u8]> {
        let blank = |b: &&u8| b.is_ascii_whitespace() && **b != b'\n';
        self.position += self.rest().iter().take_while(blank).count();
        let rest = self.rest();
        let length = rest.iter().take_while(|b| !b.is_ascii_whitespace()).count();
        self.value_start = self.position;
        self.position += length;
        (length > 0).then_some(&rest[..length])
    }

    fn parse<T: std::str::FromStr>(&mut self, what: &str) -> Result<T, MshError> {
        let Some(token) = self.token() else {
            return Err(self.error(format!("expected {what}, but the line ends")));
        };
        let value = std::str::from_utf8(token).ok().and_then(|t| t.parse().ok());
        value
            .ok_or_else(|| self.error(format!("expected {what}, found `{}`", String::from_utf8_lossy(token))))
    }

    fn raw<const N: usize>(&mut self, what: &str) -> Result<[u8; N], MshError> {
        let Some(&bytes) = self.rest().first_chunk::<N>() else {
            return Err(self.error(format!("expected {what}, but the file ends")));
        };
        self.value_start = self.position;
        self.position += N;
        Ok(bytes)
    }

    /// A Gmsh `int`.
    pub fn int(&mut self, what: &str) -> Result<i32, MshError> {
        match self.encoding {
            Encoding::Ascii => self.parse(what),
            Encoding::LittleEndian => self.raw(what).map(i32::from_le_bytes),
            Encoding::BigEndian => self.raw(what).map(i32::from_be_bytes),
        }
    }

    /// A Gmsh `size_t`.
    pub fn size(&mut self, what: &str) -> Result<u64, MshError> {
        match self.encoding {
            Encoding::Ascii => self.parse(what),
            Encoding::LittleEndian => self.raw(what).map(u64::from_le_bytes),
            Encoding::BigEndian => self.raw(what).map(u64::from_be_bytes),
        }
    }

    pub fn double(&mut self, what: &str) -> Result<f64, MshError> {
        match self.encoding {
            Encoding::Ascii => self.parse(what),
            Encoding::LittleEndian => self.raw(what).map(f64::from_le_bytes),
            Encoding::BigEndian => self.raw(what).map(f64::from_be_bytes),
        }
    }

    /// Number of items that follow. Every item takes at least one byte, so a larger number is wrong;
    /// checking it here keeps corrupt files from requesting huge allocations.
    pub fn count(&mut self, what: &str) -> Result<usize, MshError> {
        let count = self.size(what)?;
        match usize::try_from(count) {
            Ok(n) if n <= self.rest().len() => Ok(n),
            _ => Err(self.value_error(format!("{what} is {count}, more than the file can hold"))),
        }
    }
}
