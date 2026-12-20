import { afterEach, describe, expect, it, vi } from 'vitest';
import { inspectRaster, MAX_IMAGE_BYTES, readImageUpload, validateImageSignature } from './imageUpload';

const png = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6DuoAAAAASUVORK5CYII='), (value) => value.charCodeAt(0));
const file = { name: 'fixture.png', type: 'image/png', size: png.length };
afterEach(() => vi.unstubAllGlobals());
describe('bounded raster uploads', () => {
  it('accepts JPEG, PNG and WebP signatures with matching declared formats', () => {
    expect(validateImageSignature(file, png)).toBe('image/png');
    expect(validateImageSignature({ name: 'photo.jpg', type: 'image/jpeg', size: 3 }, Uint8Array.from([255, 216, 255]))).toBe('image/jpeg');
    expect(validateImageSignature({ name: 'photo.webp', type: 'image/webp', size: 12 }, Uint8Array.from([82, 73, 70, 70, 0, 0, 0, 0, 87, 69, 66, 80]))).toBe('image/webp');
  });
  it.each(['svg', 'gif', 'exe'])('rejects unsupported .%s files before reading them', async (extension) => {
    await expect(readImageUpload(new File(['content'], `bad.${extension}`, { type: 'image/png' }))).rejects.toThrow('JPEG, PNG or WebP');
  });
  it('rejects mismatched MIME, extension and magic content', () => {
    expect(() => validateImageSignature({ ...file, type: 'image/svg+xml' }, png)).toThrow('JPEG, PNG or WebP');
    expect(() => validateImageSignature({ ...file, name: 'fake.jpg', type: 'image/jpeg' }, png)).toThrow('does not match');
  });
  it('rejects empty and oversized files before preview or base64 conversion', async () => {
    await expect(readImageUpload(new File([], 'empty.png', { type: 'image/png' }))).rejects.toThrow('4 MiB');
    await expect(readImageUpload(new File([new Uint8Array(MAX_IMAGE_BYTES + 1)], 'large.png', { type: 'image/png' }))).rejects.toThrow('4 MiB');
  });
  it('checks PNG dimension bounds before browser decode', () => {
    const oversized = png.slice(); new DataView(oversized.buffer).setUint32(16, 8193);
    expect(() => inspectRaster(oversized, 'image/png')).toThrow('8,192');
  });
  it('rejects animated PNG and WebP headers', () => {
    const animatedPng = new Uint8Array(png.length + 12); animatedPng.set(png.slice(0, 33));
    animatedPng.set([0, 0, 0, 0, 97, 99, 84, 76, 0, 0, 0, 0], 33); animatedPng.set(png.slice(33), 45);
    expect(() => inspectRaster(animatedPng, 'image/png')).toThrow('Animated');
    expect(() => inspectRaster(Uint8Array.from([82, 73, 70, 70, 12, 0, 0, 0, 87, 69, 66, 80, 65, 78, 73, 77, 0, 0, 0, 0]), 'image/webp')).toThrow('Animated');
  });
  it('rejects multi-picture JPEG headers', () => {
    expect(() => inspectRaster(Uint8Array.from([255, 216, 255, 226, 0, 6, 77, 80, 70, 0, 255, 217]), 'image/jpeg')).toThrow('Multi-frame');
  });
  it('returns a local data URL and verified dimensions for a bounded still image', async () => {
    class PreviewImage {
      naturalWidth = 1; naturalHeight = 1; onload?: () => void; onerror?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal('Image', PreviewImage);
    const upload = await readImageUpload(new File([png], 'fixture.png', { type: 'image/png' }));
    expect(upload).toMatchObject({ name: 'fixture.png', bytes: png.length, width: 1, height: 1, type: 'image/png' });
    expect(upload.dataUrl).toMatch(/^data:image\/png;base64,/);
  });
});
