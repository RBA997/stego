"""RGB least-significant-bit watermarking using the original packet format."""

from PIL import Image

HEADER_BITS = 32


def embed_watermark(image_path, output_path, text):
    """Embed Latin-1 text in RGB channel order and save a lossless PNG."""
    try:
        message = text.encode("latin-1")
    except UnicodeEncodeError as error:
        raise ValueError("LSB watermarks support Latin-1 text only.") from error

    bit_length = len(message) * 8
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    channels = bytearray(image.tobytes())
    if bit_length >= 1 << HEADER_BITS or HEADER_BITS + bit_length > len(channels):
        raise ValueError("Watermark is too large for this image.")

    packet = bit_length.to_bytes(HEADER_BITS // 8, "big") + message
    position = 0
    for byte in packet:
        for shift in range(7, -1, -1):
            channels[position] = (channels[position] & 0xFE) | ((byte >> shift) & 1)
            position += 1

    Image.frombytes("RGB", image.size, bytes(channels)).save(output_path, format="PNG")
    return output_path


def extract_watermark(image_path):
    """Read the original LSB packet, returning empty text for invalid lengths."""
    with Image.open(image_path) as source:
        channels = source.convert("RGB").tobytes()

    if len(channels) < HEADER_BITS:
        return ""

    bit_length = 0
    for channel in channels[:HEADER_BITS]:
        bit_length = (bit_length << 1) | (channel & 1)

    end = HEADER_BITS + bit_length
    if bit_length % 8 or end > len(channels):
        return ""

    message = bytearray()
    for start in range(HEADER_BITS, end, 8):
        byte = 0
        for channel in channels[start:start + 8]:
            byte = (byte << 1) | (channel & 1)
        message.append(byte)

    return message.decode("latin-1")
