/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        kaionex: {
          green: '#00925F',
          'green-hover': '#007A4F',
          charcoal: '#0C111D',
          surface: '#161D2B',
          'surface-elevated': '#1E293B',
        },
      },
    },
  },
  plugins: [],
};
