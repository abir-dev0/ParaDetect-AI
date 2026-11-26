/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          50:  '#f0f4ff',
          100: '#e0eaff',
          200: '#c7d7fe',
          300: '#a5b8fc',
          400: '#7c90f8',
          500: '#4f63f1',
          600: '#1e3a8a',
          700: '#172554',
          800: '#0f1f42',
          900: '#0a1328',
          DEFAULT: '#172554',
        },
        gold: {
          50:  '#fefce8',
          100: '#fef9c3',
          200: '#fef08a',
          300: '#fde047',
          400: '#facc15',
          500: '#EAB308',
          600: '#ca8a04',
          700: '#a16207',
          800: '#854d0e',
          DEFAULT: '#EAB308',
        },
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
      backgroundImage: {
        'radial-gradient': 'radial-gradient(var(--tw-gradient-stops))',
        'navy-glow': 'radial-gradient(circle at 50% 0%, rgba(23, 37, 84, 0.08) 0%, transparent 60%)',
        'gold-glow': 'radial-gradient(circle at 100% 20%, rgba(234, 179, 8, 0.10) 0%, transparent 50%)',
      }
    },
  },
  plugins: [],
}
