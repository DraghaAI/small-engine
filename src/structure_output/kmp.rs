//! KMP failure function. Port of `matcher._kmp_failure`.

/// Compute the KMP failure table for `seq`.
pub fn kmp_failure(seq: &[i32]) -> Vec<usize> {
    let mut failure = vec![0usize; seq.len()];
    let mut k = 0usize;
    for i in 1..seq.len() {
        while k > 0 && seq[i] != seq[k] {
            k = failure[k - 1];
        }
        if seq[i] == seq[k] {
            k += 1;
        }
        failure[i] = k;
    }
    failure
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basic() {
        // "ababa" -> [0,0,1,2,3]
        assert_eq!(kmp_failure(&[0, 1, 0, 1, 0]), vec![0, 0, 1, 2, 3]);
        assert_eq!(kmp_failure(&[]), Vec::<usize>::new());
        assert_eq!(kmp_failure(&[1, 1, 1]), vec![0, 1, 2]);
        assert_eq!(kmp_failure(&[1, 2, 3]), vec![0, 0, 0]);
    }
}
