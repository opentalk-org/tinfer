const ROOT = 'xmlns="http://www.w3.org/2001/10/synthesis" xmlns:tts="urn:speech:tts:1" version="1.1"';

const BODIES: Record<string, string> = {
  en: `  <p>
    <s>Welcome to tinfer. <mark name="intro"/>Audio starts streaming before the sentence is finished.</s>
    <s>You can <prosody volume="-6dB">lower the volume</prosody>, pause <break time="400ms"/> for effect, and mark any point in time.</s>
  </p>`,
  pl: `  <p>
    <s>Witaj w tinfer. <mark name="intro"/>Dźwięk zaczyna płynąć, zanim zdanie dobiegnie końca.</s>
    <s>Możesz <prosody volume="-6dB">ściszyć głos</prosody>, zrobić pauzę <break time="400ms"/> dla efektu i oznaczyć dowolny moment.</s>
  </p>`,
};

/** The document a new session starts with, in the model's language when one is written. */
export function starterDocument(language: string): string {
  const primary = language.toLowerCase().split("-")[0];
  const body = BODIES[primary] ?? BODIES.en;
  return `<speak ${ROOT} xml:lang="${language || "en-US"}">\n${body}\n</speak>`;
}

/** A document that says `text` as one sentence. */
export function spokenDocument(language: string, text: string): string {
  const escaped = text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return `<speak ${ROOT} xml:lang="${language || "en-US"}">\n  <s>${escaped}</s>\n</speak>`;
}

export const STARTER_TEXT: Record<string, string> = {
  en: "Welcome to tinfer. Audio starts streaming before the sentence is finished.",
  pl: "Witaj w tinfer. Dźwięk zaczyna płynąć, zanim zdanie dobiegnie końca.",
};
