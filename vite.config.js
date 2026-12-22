import { defineConfig } from "vite";

export default defineConfig({
  // Exclude input-switch-polyfill from Vite's JS pre-bundler so its relative
  // `import.meta.resolve('./input-switch-polyfill.css')` fetch resolves cleanly.
  optimizeDeps: {
    exclude: ["input-switch-polyfill"],
  },
});
