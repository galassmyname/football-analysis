// Vite = l'outil qui sert la page React pendant le développement (http://localhost:5173).
// « proxy » : quand la page demande /api/... ou /fichiers/..., Vite transmet la requête
// au serveur FastAPI (port 8000). La page n'a donc pas besoin de connaître le port de l'API.
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/fichiers': 'http://127.0.0.1:8000',
    },
  },
})
