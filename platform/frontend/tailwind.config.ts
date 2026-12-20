import type { Config } from 'tailwindcss';
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: { extend: { colors: { canvas: '#101313', accent: '#c4e8a6' } } },
  plugins: [],
} satisfies Config;
