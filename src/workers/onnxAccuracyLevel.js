// Rewrites the accuracy_level of int8 MatMulNBits nodes in an ONNX graph held in memory.
// The Cohere Transcribe 2 (2B) export sets level 1 (fp32 compute), which re-dequantizes
// the weights on every run; level 4 (int8 compute, as Nano ships) runs its encoder about
// 3x faster with the same transcripts. The bytes on disk stay as the manifest proves them.
//
// ONNX files are protobuf: ModelProto.graph (field 7) holds NodeProto entries (field 1),
// each with op_type (4) and AttributeProto entries (5) carrying name (1) and int i (3).
// Only one-byte varints are rewritten, so no length prefix changes.

const FROM_LEVEL = 1;
const TO_LEVEL = 4;
const WIRE_VARINT = 0;
const WIRE_FIXED64 = 1;
const WIRE_LENGTH_DELIMITED = 2;
const WIRE_FIXED32 = 5;

function readVarint(buf, pos) {
  let value = 0;
  let shift = 0;
  let byte;
  do {
    if (pos >= buf.length) throw new Error("Truncated ONNX graph");
    byte = buf[pos++];
    value += (byte & 0x7f) * 2 ** shift;
    shift += 7;
  } while (byte & 0x80);
  return { value, end: pos };
}

// Lists the fields of one protobuf message as { field, wireType, start, end } value spans.
function readFields(buf, start, end) {
  const fields = [];
  let pos = start;
  while (pos < end) {
    const tag = readVarint(buf, pos);
    const field = tag.value >>> 3;
    const wireType = tag.value & 7;
    let valueStart = tag.end;
    let valueEnd;
    if (wireType === WIRE_VARINT) {
      valueEnd = readVarint(buf, valueStart).end;
    } else if (wireType === WIRE_FIXED64) {
      valueEnd = valueStart + 8;
    } else if (wireType === WIRE_FIXED32) {
      valueEnd = valueStart + 4;
    } else if (wireType === WIRE_LENGTH_DELIMITED) {
      const length = readVarint(buf, valueStart);
      valueStart = length.end;
      valueEnd = valueStart + length.value;
    } else {
      throw new Error(`Unsupported protobuf wire type ${wireType} in ONNX graph`);
    }
    if (valueEnd > end) throw new Error("Truncated ONNX graph");
    fields.push({ field, wireType, start: valueStart, end: valueEnd });
    pos = valueEnd;
  }
  return fields;
}

const stringField = (buf, fields, number) => {
  const found = fields.find((f) => f.field === number && f.wireType === WIRE_LENGTH_DELIMITED);
  return found ? buf.toString("utf8", found.start, found.end) : null;
};

// Returns the graph with every MatMulNBits accuracy_level of 1 raised to 4, and how many
// nodes it raised. A graph with nothing to raise comes back unchanged.
function raiseMatMulNBitsAccuracy(graphBytes) {
  const buf = Buffer.from(graphBytes);
  let raised = 0;
  for (const model of readFields(buf, 0, buf.length)) {
    if (model.field !== 7 || model.wireType !== WIRE_LENGTH_DELIMITED) continue;
    for (const entry of readFields(buf, model.start, model.end)) {
      if (entry.field !== 1 || entry.wireType !== WIRE_LENGTH_DELIMITED) continue;
      const node = readFields(buf, entry.start, entry.end);
      if (stringField(buf, node, 4) !== "MatMulNBits") continue;
      for (const attribute of node) {
        if (attribute.field !== 5 || attribute.wireType !== WIRE_LENGTH_DELIMITED) continue;
        const parts = readFields(buf, attribute.start, attribute.end);
        if (stringField(buf, parts, 1) !== "accuracy_level") continue;
        const level = parts.find((f) => f.field === 3 && f.wireType === WIRE_VARINT);
        if (level && level.end - level.start === 1 && buf[level.start] === FROM_LEVEL) {
          buf[level.start] = TO_LEVEL;
          raised++;
        }
      }
    }
  }
  return { bytes: buf, raised };
}

module.exports = { raiseMatMulNBitsAccuracy };
