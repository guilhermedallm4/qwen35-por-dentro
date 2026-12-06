import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// base relativa: o build funciona servido de qualquer pasta (GitHub Pages, artifact, file server)
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
})
