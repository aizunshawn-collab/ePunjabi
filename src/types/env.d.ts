declare module '@env' {
  export const GOOGLE_TRANSLATE_API_KEY: string;
}

// Metro resolves images to an asset id; Vite resolves them to a URL string.
declare module '*.png' {
  const value: number | string;
  export default value;
}
