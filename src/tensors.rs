use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde::de::{self, MapAccess, Visitor};

#[derive(Clone)]
pub struct Bf16Matrix {
    bytes: Arc<Vec<u8>>,
    range: std::ops::Range<usize>,
    #[cfg(target_arch = "x86_64")]
    pub packed: Arc<OnceLock<Option<crate::packed::Packed>>>,
}

impl Bf16Matrix {
    pub fn elements(&self) -> &[[u8; 2]] {
        self.bytes[self.range.clone()].as_chunks::<2>().0
    }
}

enum Storage {
    Owned(Vec<f32>),
    Shared {
        bytes: Arc<Vec<u8>>,
        offset: usize,
        len: usize,
    },
    Bf16(Bf16Matrix),
    I32 {
        bytes: Arc<Vec<u8>>,
        offset: usize,
        len: usize,
        floats: OnceLock<Vec<f32>>,
    },
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Owned(values) => f.debug_tuple("Owned").field(&values.len()).finish(),
            Self::Bf16(matrix) => f.debug_tuple("Bf16").field(&matrix.range).finish(),
            Self::Shared { bytes, offset, len } => f
                .debug_struct("Shared")
                .field("bytes_len", &bytes.len())
                .field("offset", offset)
                .field("len", len)
                .finish(),
            Self::I32 {
                bytes,
                offset,
                len,
                floats,
            } => f
                .debug_struct("I32")
                .field("bytes_len", &bytes.len())
                .field("offset", offset)
                .field("len", len)
                .field("floats_initialized", &floats.get().is_some())
                .finish(),
        }
    }
}

#[derive(Debug)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<u64>,
    storage: Storage,
}

pub fn bf16_to_f32(bytes: [u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16)
}

impl Tensor {
    pub fn bf16_matrix(&self) -> Option<&Bf16Matrix> {
        match &self.storage {
            Storage::Bf16(matrix) => Some(matrix),
            _ => None,
        }
    }

    pub fn values(&self) -> Result<&[f32]> {
        match &self.storage {
            Storage::Bf16(_) => bail!("expected a vector, got a packed BF16 matrix"),
            Storage::Owned(values) => Ok(values),
            Storage::Shared { bytes, offset, len } => {
                let slice = bytes
                    .get(*offset..*offset + *len * size_of::<f32>())
                    .context("tensor data is out of bounds")?;
                bytemuck::try_cast_slice(slice)
                    .map_err(|error| anyhow!("tensor data cannot be read as f32: {error}"))
            }
            Storage::I32 {
                bytes,
                offset,
                len,
                floats,
            } => {
                let slice = bytes
                    .get(*offset..*offset + *len * size_of::<i32>())
                    .context("tensor data is out of bounds")?;
                if let Some(values) = floats.get() {
                    return Ok(values.as_slice());
                }
                Ok(floats
                    .get_or_init(|| {
                        slice
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|chunk| i32::from_le_bytes(*chunk) as f32)
                            .collect()
                    })
                    .as_slice())
            }
        }
    }

    fn inspect_preview(&self, count: usize) -> Result<Vec<serde_json::Value>> {
        if let Some(matrix) = self.bf16_matrix() {
            return Ok(matrix
                .elements()
                .iter()
                .take(count)
                .map(|&v| inspect_value(bf16_to_f32(v)))
                .collect());
        }
        match &self.storage {
            Storage::I32 {
                bytes, offset, len, ..
            } => {
                let bytes = bytes
                    .get(*offset..*offset + *len * size_of::<i32>())
                    .context("tensor data is out of bounds")?;
                let integers = bytes.as_chunks::<4>().0;
                Ok(integers[..integers.len().min(count)]
                    .iter()
                    .map(|chunk| serde_json::json!(i32::from_le_bytes(*chunk)))
                    .collect())
            }
            _ => {
                let values = self.values()?;
                Ok(values[..values.len().min(count)]
                    .iter()
                    .map(|&value| inspect_value(value))
                    .collect())
            }
        }
    }
}

pub fn load_tensors(path: &str) -> Result<HashMap<String, Tensor>> {
    let file = Arc::new(fs::read(path).with_context(|| format!("reading {path}"))?);
    parse_tensors(file).with_context(|| format!("parsing {path}"))
}

struct RawTensorDescriptor {
    dtype: String,
    shape: Vec<serde_json::Value>,
    data_offsets: Vec<serde_json::Value>,
}

impl<'de> Deserialize<'de> for RawTensorDescriptor {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct DescriptorVisitor;

        impl<'de> Visitor<'de> for DescriptorVisitor {
            type Value = RawTensorDescriptor;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a tensor descriptor object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<RawTensorDescriptor, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut dtype = None;
                let mut shape = None;
                let mut data_offsets = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "dtype" => {
                            if dtype.is_some() {
                                return Err(de::Error::custom("duplicate field `dtype`"));
                            }
                            dtype = Some(map.next_value::<String>()?);
                        }
                        "shape" => {
                            if shape.is_some() {
                                return Err(de::Error::custom("duplicate field `shape`"));
                            }
                            shape = Some(map.next_value::<Vec<serde_json::Value>>()?);
                        }
                        "data_offsets" => {
                            if data_offsets.is_some() {
                                return Err(de::Error::custom("duplicate field `data_offsets`"));
                            }
                            data_offsets = Some(map.next_value::<Vec<serde_json::Value>>()?);
                        }
                        other => {
                            return Err(de::Error::custom(format!("unknown field `{other}`")));
                        }
                    }
                }
                let dtype = dtype.ok_or_else(|| de::Error::missing_field("dtype"))?;
                let shape = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
                let data_offsets =
                    data_offsets.ok_or_else(|| de::Error::missing_field("data_offsets"))?;
                Ok(RawTensorDescriptor {
                    dtype,
                    shape,
                    data_offsets,
                })
            }
        }

        deserializer.deserialize_map(DescriptorVisitor)
    }
}

struct Metadata;

impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct MetadataVisitor;

        impl<'de> Visitor<'de> for MetadataVisitor {
            type Value = Metadata;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a string-to-string metadata object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Metadata, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate metadata key {key:?}")));
                    }
                    let _: String = map.next_value()?;
                }
                Ok(Metadata)
            }
        }

        deserializer.deserialize_map(MetadataVisitor)
    }
}

struct Header(Vec<(String, RawTensorDescriptor)>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a safetensors header object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Header, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate tensor name {key:?}")));
                    }
                    if key == "__metadata__" {
                        let _: Metadata = map
                            .next_value()
                            .map_err(|error| de::Error::custom(format!("__metadata__: {error}")))?;
                    } else {
                        let value: RawTensorDescriptor = map
                            .next_value()
                            .map_err(|error| de::Error::custom(format!("tensor {key}: {error}")))?;
                        entries.push((key, value));
                    }
                }
                Ok(Header(entries))
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

struct TensorDescriptor {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    start: usize,
    end: usize,
    elements: usize,
}

pub fn parse_tensors(file: Arc<Vec<u8>>) -> Result<HashMap<String, Tensor>> {
    let (len_bytes, rest) = file
        .split_first_chunk::<8>()
        .context("file shorter than the 8-byte header length")?;
    let header_len = usize::try_from(u64::from_le_bytes(*len_bytes))
        .context("header length does not fit in usize")?;
    let (header_bytes, data) = rest
        .split_at_checked(header_len)
        .context("file shorter than the declared header")?;
    let mut deserializer = serde_json::Deserializer::from_slice(header_bytes);
    let Header(entries) = Header::deserialize(&mut deserializer)
        .map_err(|error| anyhow!("header is not valid JSON: {error}"))?;
    deserializer
        .end()
        .map_err(|error| anyhow!("header is not valid JSON: {error}"))?;
    let data_start = file.len() - data.len();

    let mut descriptors = Vec::new();
    for (name, info) in &entries {
        let dtype = info.dtype.clone();
        let shape = info
            .shape
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .with_context(|| format!("tensor {name}: shape dimension is not an integer"))
            })
            .collect::<Result<Vec<u64>>>()?;
        let [start, end] = match info.data_offsets.as_slice() {
            [start, end] => [
                usize::try_from(
                    start
                        .as_u64()
                        .with_context(|| format!("tensor {name}: invalid start offset"))?,
                )
                .with_context(|| format!("tensor {name}: start offset does not fit in usize"))?,
                usize::try_from(
                    end.as_u64()
                        .with_context(|| format!("tensor {name}: invalid end offset"))?,
                )
                .with_context(|| format!("tensor {name}: end offset does not fit in usize"))?,
            ],
            _ => bail!("tensor {name}: data_offsets must have two values"),
        };
        let bytes = data
            .get(start..end)
            .with_context(|| format!("tensor {name}: data range out of bounds"))?;
        let element_size = match dtype.as_str() {
            "F32" | "I32" => 4,
            "F16" | "BF16" => 2,
            other => bail!("tensor {name}: unsupported dtype {other}"),
        };
        if !bytes.len().is_multiple_of(element_size) {
            bail!("tensor {name}: data length is not a multiple of {element_size} bytes");
        }
        let elements = bytes.len() / element_size;
        let expected = shape
            .iter()
            .try_fold(1u64, |count, &dim| count.checked_mul(dim))
            .with_context(|| format!("tensor {name}: shape {shape:?} is too large"))?;
        let element_count = u64::try_from(elements)
            .with_context(|| format!("tensor {name}: element count does not fit in u64"))?;
        if element_count != expected {
            bail!(
                "tensor {name}: data holds {element_count} values but shape {shape:?} needs {expected}"
            );
        }
        descriptors.push(TensorDescriptor {
            name: name.clone(),
            dtype,
            shape,
            start,
            end,
            elements,
        });
    }
    validate_coverage(&descriptors, data.len())?;
    let shares_file = descriptors.iter().any(|d| {
        d.elements > 0
            && ((d.dtype == "BF16" && d.shape.len() == 2)
                || (d.dtype == "F32"
                    && cfg!(target_endian = "little")
                    && bytemuck::try_cast_slice::<u8, f32>(&data[d.start..d.end]).is_ok()))
    });

    let mut tensors = HashMap::with_capacity(descriptors.len());
    for descriptor in descriptors {
        let bytes = &data[descriptor.start..descriptor.end];
        let storage = match descriptor.dtype.as_str() {
            "F32" if descriptor.elements == 0 => Storage::Owned(Vec::new()),
            "F32" => {
                if cfg!(target_endian = "little")
                    && bytemuck::try_cast_slice::<u8, f32>(bytes).is_ok()
                {
                    Storage::Shared {
                        bytes: Arc::clone(&file),
                        offset: data_start + descriptor.start,
                        len: descriptor.elements,
                    }
                } else {
                    Storage::Owned(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|chunk| f32::from_bits(u32::from_le_bytes(*chunk)))
                            .collect(),
                    )
                }
            }
            "I32" => {
                let (stored_bytes, offset) = if descriptor.elements == 0 {
                    (Arc::new(Vec::new()), 0)
                } else if shares_file {
                    (Arc::clone(&file), data_start + descriptor.start)
                } else {
                    (Arc::new(bytes.to_vec()), 0)
                };
                Storage::I32 {
                    bytes: stored_bytes,
                    offset,
                    len: descriptor.elements,
                    floats: OnceLock::new(),
                }
            }
            "F16" => Storage::Owned(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| f16_to_f32(u16::from_le_bytes(*chunk)))
                    .collect(),
            ),
            "BF16" if descriptor.shape.len() == 2 && descriptor.elements > 0 => {
                Storage::Bf16(Bf16Matrix {
                    bytes: Arc::clone(&file),
                    range: data_start + descriptor.start..data_start + descriptor.end,
                    #[cfg(target_arch = "x86_64")]
                    packed: Default::default(),
                })
            }
            "BF16" => Storage::Owned(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&chunk| bf16_to_f32(chunk))
                    .collect(),
            ),
            other => bail!("tensor {}: unsupported dtype {other}", descriptor.name),
        };
        tensors.insert(
            descriptor.name,
            Tensor {
                dtype: descriptor.dtype,
                shape: descriptor.shape,
                storage,
            },
        );
    }
    Ok(tensors)
}

fn validate_coverage(descriptors: &[TensorDescriptor], data_len: usize) -> Result<()> {
    let mut ranges: Vec<(usize, usize, &str)> = descriptors
        .iter()
        .map(|descriptor| (descriptor.start, descriptor.end, descriptor.name.as_str()))
        .collect();
    ranges.sort_by_key(|&(start, end, _)| (start, end));
    let mut cursor = 0usize;
    for (start, end, name) in ranges {
        if start < cursor {
            bail!("tensor {name}: data range {start}..{end} overlaps another tensor");
        }
        if start > cursor {
            bail!(
                "tensor {name}: data range starts at byte {start}, leaving a gap after byte {cursor}"
            );
        }
        cursor = end.max(cursor);
    }
    if cursor != data_len {
        bail!(
            "safetensors file has {} unreferenced trailing bytes",
            data_len - cursor
        );
    }
    Ok(())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let fraction = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let mut fraction = fraction;
            let mut shift = 0u32;
            while fraction & 0x0400 == 0 {
                fraction <<= 1;
                shift += 1;
            }
            sign | ((113 - shift) << 23) | ((fraction & 0x03ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(value)
}

fn inspect_value(value: f32) -> serde_json::Value {
    if value.is_finite() {
        return serde_json::json!(value);
    }
    serde_json::Value::String(
        if value.is_nan() {
            "NaN"
        } else if value.is_sign_positive() {
            "+Inf"
        } else {
            "-Inf"
        }
        .to_string(),
    )
}

pub fn inspect(path: &str) -> Result<String> {
    let tensors = load_tensors(path)?;
    let mut entries: Vec<(&str, &Tensor)> = tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    entries.sort_unstable_by_key(|(name, _)| *name);
    let summaries = entries
        .into_iter()
        .map(|(name, tensor)| -> Result<serde_json::Value> {
            let first = tensor.inspect_preview(4)?;
            Ok(serde_json::json!({
                "name": name,
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "first": first,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_string(&summaries).context("serializing tensor summary to JSON")
}

pub fn columns(tensor: &Tensor) -> Result<usize> {
    let [_, cols] = tensor.shape.as_slice() else {
        bail!("expected a two-dimensional tensor");
    };
    usize::try_from(*cols).context("column count does not fit in usize")
}

pub fn row_count(tensor: &Tensor) -> Result<usize> {
    let [rows, _] = tensor.shape.as_slice() else {
        bail!("expected a two-dimensional tensor");
    };
    usize::try_from(*rows).context("row count does not fit in usize")
}

pub fn row(tensor: &Tensor, index: usize) -> Result<Cow<'_, [f32]>> {
    let rows = row_count(tensor)?;
    let width = columns(tensor)?;
    if index >= rows {
        bail!(
            "row {index} out of bounds for tensor with shape {:?}",
            tensor.shape
        );
    }
    let start = index.checked_mul(width).context("row offset overflow")?;
    let end = start.checked_add(width).context("row end overflow")?;
    if let Some(matrix) = tensor.bf16_matrix() {
        let row = matrix
            .elements()
            .get(start..end)
            .with_context(|| format!("row {index} out of bounds"))?;
        return Ok(Cow::Owned(row.iter().copied().map(bf16_to_f32).collect()));
    }
    tensor
        .values()?
        .get(start..end)
        .map(Cow::Borrowed)
        .with_context(|| format!("row {index} out of bounds"))
}

pub fn tensor<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor> {
    tensors.get(name).with_context(|| format!("missing {name}"))
}

// Per-layer shape checks catch missing weights. Also reject layers the model would skip.
pub fn check_layer_indices(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
    count: usize,
) -> Result<()> {
    for name in tensors.keys() {
        if let Some((index, _)) = name.strip_prefix(prefix).and_then(|s| s.split_once('.'))
            && !matches!(index.parse::<usize>(), Ok(i) if i < count)
        {
            bail!("{name}: layer index out of range for {count} configured layers");
        }
    }
    Ok(())
}

pub struct TensorChecks<'a> {
    remaining: HashMap<&'a str, &'a Tensor>,
}

impl<'a> TensorChecks<'a> {
    pub fn new(tensors: &'a HashMap<String, Tensor>) -> Self {
        Self {
            remaining: tensors.iter().map(|(name, t)| (name.as_str(), t)).collect(),
        }
    }

    pub fn take(&mut self, name: &str) -> Result<&'a Tensor> {
        self.remaining
            .remove(name)
            .with_context(|| format!("missing {name}"))
    }

    pub fn expect_shape(&mut self, name: &str, expected: &[usize]) -> Result<&'a Tensor> {
        let tensor = self.take(name)?;
        if !tensor
            .shape
            .iter()
            .copied()
            .eq(expected.iter().map(|&dim| dim as u64))
        {
            bail!(
                "{name} has shape {:?} but expected {expected:?}",
                tensor.shape
            );
        }
        Ok(tensor)
    }

    pub fn finish(self) -> Result<()> {
        if let Some(name) = self.remaining.into_keys().min() {
            bail!("unsupported tensor {name}");
        }
        Ok(())
    }
}

#[cfg(test)]
pub fn test_bf16_matrix(shape: Vec<u64>, bits: impl Iterator<Item = u16>) -> Tensor {
    let bytes: Vec<_> = bits.flat_map(u16::to_le_bytes).collect();
    Tensor {
        dtype: "BF16".to_string(),
        shape,
        storage: Storage::Bf16(Bf16Matrix {
            range: 0..bytes.len(),
            bytes: Arc::new(bytes),
            #[cfg(target_arch = "x86_64")]
            packed: Default::default(),
        }),
    }
}

#[cfg(test)]
pub fn test_tensor(shape: Vec<u64>, values: Vec<f32>) -> Tensor {
    Tensor {
        dtype: "F32".to_string(),
        shape,
        storage: Storage::Owned(values),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use test_tensor as tensor;

    fn safetensors_bytes(header: serde_json::Value, data: &[u8]) -> Vec<u8> {
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(data);
        bytes
    }

    fn safetensors_bytes_with_alignment(
        header: &serde_json::Value,
        data: &[u8],
        aligned: bool,
    ) -> Vec<u8> {
        let header_bytes = serde_json::to_vec(header).unwrap();
        for pad in 0..4 {
            let header_len = header_bytes.len() + pad;
            let mut bytes = Vec::with_capacity(8 + header_len + data.len());
            bytes.extend_from_slice(&(header_len as u64).to_le_bytes());
            bytes.extend_from_slice(&header_bytes);
            bytes.extend(std::iter::repeat_n(b' ', pad));
            let is_aligned =
                (bytes.as_ptr() as usize + bytes.len()).is_multiple_of(std::mem::align_of::<f32>());
            if is_aligned == aligned {
                bytes.extend_from_slice(data);
                return bytes;
            }
        }
        unreachable!("padding of 0..4 bytes covers every alignment");
    }

    #[test]
    fn columns_reads_second_dimension() {
        let t = tensor(vec![2, 3], vec![0.0; 6]);
        assert_eq!(columns(&t).unwrap(), 3);
    }

    #[test]
    fn columns_rejects_non_2d() {
        let t = tensor(vec![3], vec![0.0; 3]);
        assert!(columns(&t).is_err());
    }

    #[test]
    fn row_returns_expected_slice() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(row(&t, 1).unwrap().as_ref(), &[3.0, 4.0]);
    }

    #[test]
    fn row_rejects_out_of_bounds() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(row(&t, 2).is_err());
    }

    #[test]
    fn row_rejects_overflow() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(row(&t, usize::MAX).is_err());
    }

    #[test]
    fn parse_tensors_reads_f32_and_i32_tensors() {
        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        for value in [1i32, -2, 3] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "ids": {"dtype": "I32", "shape": [1, 3], "data_offsets": [16, 28]},
        });
        let tensors = parse_tensors(Arc::new(safetensors_bytes(header, &data))).unwrap();
        let weights = tensors.get("weights").unwrap();
        assert_eq!(weights.dtype, "F32");
        assert_eq!(weights.shape, vec![2, 2]);
        assert_eq!(row(weights, 1).unwrap().as_ref(), &[3.0, 4.0]);
        let ids = tensors.get("ids").unwrap();
        assert_eq!(ids.dtype, "I32");
        assert!(matches!(
            &ids.storage,
            Storage::I32 { floats, .. } if floats.get().is_none()
        ));
        assert_eq!(
            ids.inspect_preview(3).unwrap(),
            vec![
                serde_json::json!(1),
                serde_json::json!(-2),
                serde_json::json!(3)
            ]
        );
        assert!(matches!(
            &ids.storage,
            Storage::I32 { floats, .. } if floats.get().is_none()
        ));
        assert_eq!(row(ids, 0).unwrap().as_ref(), &[1.0, -2.0, 3.0]);
        assert!(matches!(
            &ids.storage,
            Storage::I32 { floats, .. } if floats.get().is_some()
        ));
    }

    #[test]
    fn parse_tensors_borrows_aligned_f32_data() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
        });
        let mut data = Vec::new();
        for value in [1.5f32, -2.5] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let bytes = safetensors_bytes_with_alignment(&header, &data, true);
        let tensors = parse_tensors(Arc::new(bytes)).unwrap();
        let weights = tensors.get("weights").unwrap();
        if cfg!(target_endian = "little") {
            assert!(matches!(weights.storage, Storage::Shared { .. }));
        } else {
            assert!(matches!(weights.storage, Storage::Owned(_)));
        }
        assert_eq!(row(weights, 0).unwrap().as_ref(), &[1.5, -2.5]);
    }

    #[test]
    fn parse_tensors_copies_misaligned_f32_data() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
        });
        let mut data = Vec::new();
        for value in [1.5f32, -2.5] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let bytes = safetensors_bytes_with_alignment(&header, &data, false);
        let tensors = parse_tensors(Arc::new(bytes)).unwrap();
        let weights = tensors.get("weights").unwrap();
        assert!(matches!(weights.storage, Storage::Owned(_)));
        assert_eq!(row(weights, 0).unwrap().as_ref(), &[1.5, -2.5]);
    }

    #[test]
    fn parse_tensors_rejects_short_file() {
        let error = parse_tensors(Arc::new(b"abc".to_vec()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("8-byte header length"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_truncated_header() {
        let mut bytes = 100u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        let error = parse_tensors(Arc::new(bytes)).unwrap_err().to_string();
        assert!(
            error.contains("shorter than the declared header"),
            "{error}"
        );
    }

    #[test]
    fn parse_tensors_rejects_invalid_header_json() {
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"[]");
        let error = parse_tensors(Arc::new(bytes)).unwrap_err().to_string();
        assert!(error.contains("header is not valid JSON"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_unsupported_dtype() {
        let header = serde_json::json!({
            "weights": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 8])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("unsupported dtype F64"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_partial_f32_data() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [1], "data_offsets": [0, 3]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 3])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a multiple of 4 bytes"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_out_of_bounds_offsets() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [2], "data_offsets": [0, 16]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("data range out of bounds"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_shape_mismatch() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 12]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 12])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("data holds 3 values"), "{error}");
        assert!(error.contains("shape [2, 2] needs 4"), "{error}");
    }

    #[test]
    fn f16_to_f32_matches_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7c00) > 0.0);
        assert!(f16_to_f32(0xfc00).is_infinite() && f16_to_f32(0xfc00) < 0.0);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn parse_tensors_reads_f16_and_bf16_tensors() {
        let mut data = Vec::new();
        for bits in [0x3c00u16, 0x4000, 0xbc00] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        for bits in [0x3f80u16, 0x4000, 0xc000] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        let header = serde_json::json!({
            "half": {"dtype": "F16", "shape": [1, 3], "data_offsets": [0, 6]},
            "brain": {"dtype": "BF16", "shape": [1, 3], "data_offsets": [6, 12]},
        });
        let tensors = parse_tensors(Arc::new(safetensors_bytes(header, &data))).unwrap();
        assert_eq!(
            row(tensors.get("half").unwrap(), 0).unwrap().as_ref(),
            &[1.0, 2.0, -1.0]
        );
        assert_eq!(
            row(tensors.get("brain").unwrap(), 0).unwrap().as_ref(),
            &[1.0, 2.0, -2.0]
        );
    }

    #[test]
    fn bf16_matrix_shares_misaligned_bytes_and_preserves_special_values() {
        let bits = [0x8000u16, 1, 0x7f80, 0xff80, 0x7fc1, 0xbf80];
        let data: Vec<_> = bits.into_iter().flat_map(u16::to_le_bytes).collect();
        let mut header =
            r#"{"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#.to_string();
        if header.len().is_multiple_of(2) {
            header.push(' ');
        }
        let file = Arc::new(raw_safetensors(&header, &data));
        let tensors = parse_tensors(file.clone()).unwrap();
        let w = &tensors["w"];
        assert!(Arc::ptr_eq(&w.bf16_matrix().unwrap().bytes, &file));
        for i in 0..2 {
            let values = row(w, i).unwrap();
            for (j, v) in values.iter().enumerate() {
                assert_eq!(v.to_bits(), u32::from(bits[i * 3 + j]) << 16);
            }
        }
        let preview = w.inspect_preview(5).unwrap();
        assert_eq!(&preview[2..], &["+Inf", "-Inf", "NaN"]);
        assert!(row(w, 2).is_err());
    }

    #[test]
    fn parse_tensors_rejects_overlapping_ranges() {
        let header = serde_json::json!({
            "a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
            "b": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("overlaps another tensor"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_gaps_between_ranges() {
        let header = serde_json::json!({
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        });
        let data = [0u8; 12];
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &data)))
            .unwrap_err()
            .to_string();
        assert!(error.contains("leaving a gap"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_trailing_bytes() {
        let header = serde_json::json!({
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 8])))
            .unwrap_err()
            .to_string();
        assert!(error.contains("unreferenced trailing bytes"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_duplicate_tensor_names() {
        let header = r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#;
        let header_bytes = header.as_bytes();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_bytes);
        bytes.extend_from_slice(&[0u8; 4]);
        let error = parse_tensors(Arc::new(bytes)).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("duplicate tensor name \"a\""), "{error}");
    }

    #[test]
    fn parse_tensors_allows_empty_tensors_but_rejects_rows_in_them() {
        let header = serde_json::json!({
            "empty": {"dtype": "F32", "shape": [0, 3], "data_offsets": [0, 0]},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        });
        let mut data = Vec::new();
        data.extend_from_slice(&1.0f32.to_le_bytes());
        let tensors = parse_tensors(Arc::new(safetensors_bytes(header, &data))).unwrap();
        let empty = tensors.get("empty").unwrap();
        assert_eq!(row_count(empty).unwrap(), 0);
        assert_eq!(columns(empty).unwrap(), 3);
        let error = row(empty, 0).unwrap_err().to_string();
        assert!(error.contains("out of bounds"), "{error}");
    }

    #[test]
    fn parse_tensors_errors_name_the_tensor_on_bad_shape_and_offsets() {
        let header = serde_json::json!({
            "bad_shape": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4])))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("tensor bad_shape: shape dimension is not an integer"),
            "{error}"
        );
        let header = serde_json::json!({
            "bad_offset": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4])))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("tensor bad_offset: invalid start offset"),
            "{error}"
        );
    }

    fn raw_safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let header_bytes = header.as_bytes();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header_bytes);
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn parse_tensors_rejects_duplicate_descriptor_fields() {
        let header =
            r#"{"w": {"dtype": "F32", "dtype": "I32", "shape": [1], "data_offsets": [0, 4]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&1.0f32.to_le_bytes());
        let error = parse_tensors(Arc::new(raw_safetensors(header, &data))).unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("tensor w: duplicate field `dtype`"),
            "{error}"
        );
    }

    #[test]
    fn parse_tensors_rejects_positional_descriptors() {
        let header = r#"{"w": ["F32", [1], [0, 4]]}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&1.0f32.to_le_bytes());
        let error = parse_tensors(Arc::new(raw_safetensors(header, &data))).unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("tensor w:") && error.contains("expected a tensor descriptor object"),
            "{error}"
        );
    }

    #[test]
    fn parse_tensors_rejects_unknown_descriptor_fields() {
        let header = r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": 1}}"#;
        let error = parse_tensors(Arc::new(raw_safetensors(header, &[0u8; 4]))).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("tensor w: unknown field `extra`"), "{error}");
    }

    #[test]
    fn parse_tensors_accepts_string_metadata() {
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        });
        let tensors = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4]))).unwrap();
        assert!(tensors.contains_key("w"));
    }

    #[test]
    fn parse_tensors_rejects_non_string_metadata() {
        let header = serde_json::json!({
            "__metadata__": {"format": 1},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        });
        let error = parse_tensors(Arc::new(safetensors_bytes(header, &[0u8; 4]))).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("__metadata__"), "{error}");
    }

    #[test]
    fn parse_tensors_releases_file_without_shared_weights() {
        let mut data = Vec::new();
        for bits in [0x3f80u16, 0x4000] {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        data.extend_from_slice(&42i32.to_le_bytes());
        let header = serde_json::json!({
            "bf16": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "empty": {"dtype": "I32", "shape": [0], "data_offsets": [4, 4]},
            "scalar": {"dtype": "I32", "shape": [1], "data_offsets": [4, 8]},
            "empty_f32": {"dtype": "F32", "shape": [0], "data_offsets": [8, 8]},
            "empty_bf16": {"dtype": "BF16", "shape": [0, 3], "data_offsets": [8, 8]},
        });
        let file = Arc::new(safetensors_bytes(header, &data));
        let tensors = parse_tensors(Arc::clone(&file)).unwrap();
        assert_eq!(Arc::strong_count(&file), 1);
        assert_eq!(tensors.get("bf16").unwrap().values().unwrap(), &[1.0, 2.0]);
        assert!(
            tensors
                .get("empty")
                .unwrap()
                .inspect_preview(4)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            tensors.get("scalar").unwrap().inspect_preview(4).unwrap(),
            vec![serde_json::json!(42)]
        );
        assert_eq!(tensors.get("scalar").unwrap().values().unwrap(), &[42.0]);
        let empty_f32 = tensors.get("empty_f32").unwrap();
        assert!(empty_f32.values().unwrap().is_empty());
        assert!(matches!(&empty_f32.storage, Storage::Owned(values) if values.is_empty()));
    }

    #[test]
    fn inspect_preserves_exact_i32_values() {
        let values = [16_777_217i32, i32::MAX, -2_147_483_647, -16_777_217];
        let mut data = Vec::new();
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let header = serde_json::json!({
            "ids": {"dtype": "I32", "shape": [4], "data_offsets": [0, 16]},
        });
        let path = std::env::temp_dir().join(format!(
            "ekroe-inspect-i32-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, safetensors_bytes(header, &data)).unwrap();
        let output = inspect(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let parsed: serde_json::Value = serde_json::from_str(&output).unwrap();
        let first = parsed[0]["first"].as_array().unwrap();
        let reported: Vec<i64> = first.iter().map(|value| value.as_i64().unwrap()).collect();
        assert_eq!(
            reported,
            values
                .iter()
                .map(|&value| i64::from(value))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn inspect_labels_non_finite_preview_values() {
        let header = serde_json::json!({
            "w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        });
        let mut data = Vec::new();
        for value in [1.5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let path =
            std::env::temp_dir().join(format!("ekroe-inspect-{}.safetensors", std::process::id()));
        std::fs::write(&path, safetensors_bytes(header, &data)).unwrap();
        let output = inspect(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let parsed: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(
            parsed[0]["first"],
            serde_json::json!([1.5, "NaN", "+Inf", "-Inf"])
        );
    }

    #[test]
    fn parse_tensors_rejects_duplicate_metadata_keys() {
        let header = r#"{"__metadata__": {"format": "pt", "format": "np"}, "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#;
        let error = parse_tensors(Arc::new(raw_safetensors(header, &[0u8; 4]))).unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("duplicate metadata key \"format\""),
            "{error}"
        );
    }
}
