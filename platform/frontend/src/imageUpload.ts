export const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
export const MAX_IMAGE_PIXELS = 32_000_000;
export const MAX_IMAGE_DIMENSION = 8192;

export interface UploadedImage {
  name: string;
  dataUrl: string;
  bytes: number;
  width: number;
  height: number;
  type: 'image/jpeg' | 'image/png' | 'image/webp';
}

export function validateImageSignature(file: Pick<File, 'name' | 'size' | 'type'>, bytes: Uint8Array): UploadedImage['type'] {
  if (!file.size || file.size > MAX_IMAGE_BYTES) throw new Error('Choose a non-empty image of 4 MiB or less.');
  const extension = file.name.toLowerCase().split('.').pop();
  const extensionTypes: Record<string, UploadedImage['type']> = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp' };
  const expected = extensionTypes[extension || ''];
  if (!expected || (file.type && file.type !== expected)) throw new Error('Choose a JPEG, PNG or WebP image. SVG, GIF and other formats are not supported.');
  const png = [137, 80, 78, 71, 13, 10, 26, 10].every((value, index) => bytes[index] === value);
  const jpeg = bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  const webp = String.fromCharCode(...bytes.slice(0, 4)) === 'RIFF' && String.fromCharCode(...bytes.slice(8, 12)) === 'WEBP';
  const detected = png ? 'image/png' : jpeg ? 'image/jpeg' : webp ? 'image/webp' : null;
  if (detected !== expected) throw new Error('The image content does not match its file format. Choose a valid JPEG, PNG or WebP file.');
  return expected;
}

function validateDimensions(width: number, height: number) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1
    || width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION || width * height > MAX_IMAGE_PIXELS) {
    throw new Error('Choose an image no larger than 8,192 pixels per side and 32 megapixels.');
  }
}

/** Inspect raster headers before the browser decodes the preview. The API repeats all checks. */
export function inspectRaster(bytes: Uint8Array, type: UploadedImage['type']): void {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (offset: number) => String.fromCharCode(...bytes.slice(offset, offset + 4));
  if (type === 'image/png') {
    if (bytes.length < 33 || tag(12) !== 'IHDR') throw new Error('The PNG header is damaged or incomplete.');
    validateDimensions(view.getUint32(16), view.getUint32(20));
    for (let offset = 8; offset + 12 <= bytes.length;) {
      const length = view.getUint32(offset);
      if (tag(offset + 4) === 'acTL') throw new Error('Animated or multi-frame images are not supported. Choose a still image.');
      if (offset + length + 12 > bytes.length) throw new Error('The PNG file is damaged or incomplete.');
      offset += length + 12;
    }
  } else if (type === 'image/webp') {
    for (let offset = 12; offset + 8 <= bytes.length;) {
      const name = tag(offset); const length = view.getUint32(offset + 4, true); const start = offset + 8;
      if (start + length > bytes.length) throw new Error('The WebP file is damaged or incomplete.');
      if (name === 'ANIM' || name === 'ANMF' || (name === 'VP8X' && (bytes[start] & 2))) {
        throw new Error('Animated or multi-frame images are not supported. Choose a still image.');
      }
      const little24 = (index: number) => bytes[index] + (bytes[index + 1] << 8) + (bytes[index + 2] << 16);
      if (name === 'VP8X' && length >= 10) validateDimensions(1 + little24(start + 4), 1 + little24(start + 7));
      if (name === 'VP8 ' && length >= 10 && bytes[start + 3] === 157 && bytes[start + 4] === 1 && bytes[start + 5] === 42) {
        validateDimensions(view.getUint16(start + 6, true) & 16383, view.getUint16(start + 8, true) & 16383);
      }
      if (name === 'VP8L' && length >= 5 && bytes[start] === 47) {
        validateDimensions(1 + bytes[start + 1] + ((bytes[start + 2] & 63) << 8), 1 + (bytes[start + 2] >> 6) + (bytes[start + 3] << 2) + ((bytes[start + 4] & 15) << 10));
      }
      offset = start + length + (length % 2);
    }
  } else {
    for (let offset = 2; offset + 4 < bytes.length;) {
      if (bytes[offset] !== 255) break;
      while (bytes[offset] === 255) offset++;
      const marker = bytes[offset++];
      if (marker === 218 || marker === 217) break;
      if (marker === 1 || (marker >= 208 && marker <= 215)) continue;
      const length = view.getUint16(offset);
      if (length < 2 || offset + length > bytes.length) throw new Error('The JPEG file is damaged or incomplete.');
      if (marker === 226 && tag(offset + 2) === 'MPF\0') throw new Error('Multi-frame images are not supported. Choose a still image.');
      if ([192, 193, 194, 195, 197, 198, 199, 201, 202, 203, 205, 206, 207].includes(marker) && length >= 7) {
        validateDimensions(view.getUint16(offset + 5), view.getUint16(offset + 3));
      }
      offset += length;
    }
  }
}

/** Read a bounded raster file locally; never fetch an external image URL. */
export async function readImageUpload(file: File): Promise<UploadedImage> {
  // Validate size and declared format before reading any file content.
  if (!file.size || file.size > MAX_IMAGE_BYTES) throw new Error('Choose a non-empty image of 4 MiB or less.');
  if (!/\.(jpe?g|png|webp)$/i.test(file.name) || (file.type && !['image/jpeg', 'image/png', 'image/webp'].includes(file.type))) {
    throw new Error('Choose a JPEG, PNG or WebP image. SVG, GIF and other formats are not supported.');
  }
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('The image could not be read. Please choose it again.'));
    reader.onload = () => typeof reader.result === 'string' ? resolve(reader.result) : reject(new Error('The image could not be read.'));
    reader.readAsDataURL(file);
  });
  const encoded = dataUrl.split(',')[1];
  if (!encoded) throw new Error('The image is empty or unreadable.');
  const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
  const type = validateImageSignature(file, bytes);
  inspectRaster(bytes, type);
  // An empty MIME declaration is replaced with the verified raster type.
  const safeDataUrl = `data:${type};base64,${encoded}`;
  const dimensions = await new Promise<{ width: number; height: number }>((resolve, reject) => {
    const image = new window.Image();
    const timeout = setTimeout(() => { image.src = ''; reject(new Error('Image preview timed out. Please choose another file.')); }, 10_000);
    image.onerror = () => { clearTimeout(timeout); reject(new Error('The image is damaged or cannot be decoded.')); };
    image.onload = () => { clearTimeout(timeout); resolve({ width: image.naturalWidth, height: image.naturalHeight }); };
    image.src = safeDataUrl;
  });
  validateDimensions(dimensions.width, dimensions.height);
  return { name: file.name, dataUrl: safeDataUrl, bytes: file.size, type, ...dimensions };
}
