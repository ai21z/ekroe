use anyhow::{Context, Result, bail};

use crate::tensors::Tensor;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot inputs must have the same length");
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for (sum, (x, y)) in sums.iter_mut().zip(x.iter().zip(y)) {
            *sum += x * y;
        }
    }
    let mut total = sums.iter().sum::<f32>();
    for (x, y) in a_tail.iter().zip(b_tail) {
        total += x * y;
    }
    total
}

pub fn dot_rows(input: &[f32], weight: &Tensor) -> Result<Vec<f32>> {
    let [rows, columns] = weight.shape.as_slice() else {
        bail!("weight must have shape [rows, columns]");
    };
    let rows = usize::try_from(*rows).context("row count does not fit in usize")?;
    let columns = usize::try_from(*columns).context("column count does not fit in usize")?;
    if input.len() != columns {
        bail!("row has {} numbers, weight expects {columns}", input.len());
    }
    if columns == 0 {
        bail!("weight must have a positive column count");
    }
    let values = weight.values()?;
    if values.len()
        != rows
            .checked_mul(columns)
            .context("weight shape is too large")?
    {
        bail!("weight data does not match its shape");
    }
    let mut output = Vec::with_capacity(rows);
    for weight_row in values.chunks_exact(columns) {
        output.push(dot(input, weight_row));
    }
    Ok(output)
}

pub fn softmax_in_place(weights: &mut [f32]) {
    let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for weight in weights.iter_mut() {
        *weight = (*weight - max).exp();
    }
    let total: f32 = weights.iter().sum();
    for weight in weights.iter_mut() {
        *weight /= total;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn linear(row: &[f32], weight: &Tensor, bias: &Tensor) -> Result<Vec<f32>> {
    let [in_dim, out_dim] = weight.shape.as_slice() else {
        bail!("weight must have shape [in, out]");
    };
    let in_dim = usize::try_from(*in_dim).context("input size does not fit in usize")?;
    let out_dim = usize::try_from(*out_dim).context("output size does not fit in usize")?;
    if row.len() != in_dim {
        bail!("row has {} numbers, weight expects {in_dim}", row.len());
    }
    let bias_values = bias.values()?;
    if bias_values.len() != out_dim {
        bail!(
            "bias has {} numbers, weight produces {out_dim}",
            bias_values.len()
        );
    }
    let weight_values = weight.values()?;
    let mut out = bias_values.to_vec();
    for (i, &input) in row.iter().enumerate() {
        let start = i * out_dim;
        let weight_row = weight_values
            .get(start..start + out_dim)
            .context("weight data does not match its shape")?;
        for (value, &w) in out.iter_mut().zip(weight_row) {
            *value += input * w;
        }
    }
    Ok(out)
}

pub fn linear_transposed(row: &[f32], weight: &Tensor, bias: Option<&Tensor>) -> Result<Vec<f32>> {
    let [out_dim, in_dim] = weight.shape.as_slice() else {
        bail!("weight must have shape [out, in]");
    };
    let out_dim = usize::try_from(*out_dim).context("output size does not fit in usize")?;
    let in_dim = usize::try_from(*in_dim).context("input size does not fit in usize")?;
    if row.len() != in_dim {
        bail!("row has {} numbers, weight expects {in_dim}", row.len());
    }
    let weight_values = weight.values()?;
    if weight_values.len() != out_dim * in_dim {
        bail!("weight data does not match its shape");
    }
    let bias_values = match bias {
        Some(bias) => {
            let values = bias.values()?;
            if values.len() != out_dim {
                bail!(
                    "bias has {} numbers, weight produces {out_dim}",
                    values.len()
                );
            }
            Some(values)
        }
        None => None,
    };
    let mut out = Vec::with_capacity(out_dim);
    for (index, weight_row) in weight_values.chunks_exact(in_dim).enumerate() {
        let mut value = dot(row, weight_row);
        if let Some(bias_values) = bias_values {
            value += bias_values[index];
        }
        out.push(value);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::tensors::test_tensor as tensor;

    fn softmax(scores: &[f32]) -> Vec<f32> {
        let mut weights = scores.to_vec();
        softmax_in_place(&mut weights);
        weights
    }

    #[test]
    fn dot_multiplies_and_sums() {
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
    }

    #[test]
    fn dot_handles_more_than_one_vector_lane() {
        let a: Vec<f32> = (0..17).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..17).map(|i| (17 - i) as f32).collect();
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - expected).abs() < 1e-3);
    }

    #[test]
    fn dot_rows_matches_row_dots() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(dot_rows(&[1.0, 0.5], &weight).unwrap(), vec![2.0, 5.0]);
        let error = dot_rows(&[1.0], &weight).unwrap_err().to_string();
        assert!(error.contains("weight expects 2"), "{error}");
        let error = dot_rows(&[1.0, 0.5], &tensor(vec![2, 2], vec![1.0]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("does not match its shape"), "{error}");
    }

    #[test]
    fn softmax_of_single_score_is_one() {
        assert_eq!(softmax(&[3.5]), vec![1.0]);
    }

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        assert_eq!(softmax(&[0.0, 0.0]), vec![0.5, 0.5]);
    }

    #[test]
    fn softmax_weights_follow_score_gaps() {
        let weights = softmax(&[2.0, 4.0]);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((weights[1] - 0.8808).abs() < 1e-3);
    }

    #[test]
    fn silu_matches_reference_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);
        assert!((silu(-1.0) + 0.2689414).abs() < 1e-5);
        assert!((silu(2.0) - 1.7615942).abs() < 1e-5);
    }

    #[test]
    fn linear_multiplies_row_and_adds_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        assert_eq!(
            linear(&[1.0, 0.0], &weight, &bias).unwrap(),
            vec![11.0, 22.0]
        );
    }

    #[test]
    fn linear_rejects_mismatched_row() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        assert!(linear(&[1.0], &weight, &bias).is_err());
    }

    #[test]
    fn linear_rejects_mismatched_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![1], vec![0.0]);
        assert!(linear(&[1.0, 0.0], &weight, &bias).is_err());
    }

    #[test]
    fn linear_transposed_uses_rows_as_outputs() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            linear_transposed(&[1.0, 0.0], &weight, None).unwrap(),
            vec![1.0, 3.0]
        );
    }

    #[test]
    fn linear_transposed_adds_optional_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        assert_eq!(
            linear_transposed(&[1.0, 0.0], &weight, Some(&bias)).unwrap(),
            vec![11.0, 23.0]
        );
    }

    #[test]
    fn linear_transposed_rejects_mismatched_inputs() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(linear_transposed(&[1.0], &weight, None).is_err());
        let bias = tensor(vec![1], vec![0.0]);
        assert!(linear_transposed(&[1.0, 0.0], &weight, Some(&bias)).is_err());
    }
}
