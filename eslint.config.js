import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import globals from 'globals';

export default tseslint.config(
  {
    ignores: ['dist/**', 'node_modules/**', 'public/**', '**/*.wgsl', 'target/**', 'crates/**', 'integrations/**/dist/**'],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'module',
      // The engine runs in the browser, tooling/tests in node; WebGPU types come
      // from @webgpu/types. Provide all three global sets.
      globals: {
        ...globals.browser,
        ...globals.node,
        GPUBufferUsage: 'readonly',
        GPUMapMode: 'readonly',
      },
    },
    rules: {
      '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
    },
  },
);
