from PIL import Image


def text_to_bits(text):
    return ''.join(format(ord(c), '08b') for c in text)


def bits_to_text(bits):
    text = ""
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) == 8:
            text += chr(int(byte, 2))
    return text


def embed_watermark(image_path, output_path, text):
    img = Image.open(image_path).convert("RGB")
    pixels = list(img.getdata())

    bits = text_to_bits(text)
    payload = format(len(bits), '032b') + bits

    new_pixels = []
    i = 0

    for (r, g, b) in pixels:
        if i < len(payload):
            r = (r & ~1) | int(payload[i]); i += 1
        if i < len(payload):
            g = (g & ~1) | int(payload[i]); i += 1
        if i < len(payload):
            b = (b & ~1) | int(payload[i]); i += 1

        new_pixels.append((r, g, b))

    out = Image.new("RGB", img.size)
    out.putdata(new_pixels)
    out.save(output_path)

    return output_path


def extract_watermark(image_path):
    img = Image.open(image_path).convert("RGB")
    pixels = list(img.getdata())

    bits = ""
    for (r, g, b) in pixels:
        bits += str(r & 1)
        bits += str(g & 1)
        bits += str(b & 1)

    length = int(bits[:32], 2)
    message_bits = bits[32:32 + length]

    return bits_to_text(message_bits)
