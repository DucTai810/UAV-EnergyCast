import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';
// Redesigned interface (polish phase). Same backend and endpoints as web/smart_city/frontend; dev port 5181.
export default defineConfig({plugins: [react()], server: {host: '127.0.0.1', port: 5181, proxy: {'/api': 'http://127.0.0.1:8010', '/ws': {target: 'ws://127.0.0.1:8010', ws: true}}}});
