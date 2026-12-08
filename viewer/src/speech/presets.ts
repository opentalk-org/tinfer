/** Texts to try at once, by the language's primary subtag, shortest first. */
const BUILT_IN: Record<string, string[]> = {
  pl: [
    "Tak, oczywiście.",
    "Proszę chwilę poczekać.",
    "Czy mogę prosić o pani imię i nazwisko?",
    "Dziękuję, już sprawdzam pani zamówienie.",
    "Niestety nie słyszę pani wyraźnie, proszę powtórzyć.",
    "Dzień dobry, tu wirtualna asystentka biura obsługi. W czym mogę pomóc?",
    "Paczka została nadana wczoraj o godzinie 14:35 i powinna dotrzeć do pani jutro przed południem.",
    "Rachunek za grudzień wynosi 249 złotych i 90 groszy, a termin płatności mija 15 stycznia 2027 roku.",
    "Rozumiem. W takim razie proponuję przełożyć wizytę na przyszły wtorek na godzinę dziesiątą albo na czwartek po piętnastej. Która z tych pór bardziej pani odpowiada?",
    "Szanowni Państwo, uprzejmie informujemy, że od przyszłego poniedziałku nasze biuro obsługi klienta zmienia godziny pracy. W dni powszednie będziemy do Państwa dyspozycji od ósmej rano do szesnastej, a w soboty wyjątkowo tylko do dwunastej w południe.",
  ],
  en: [
    "Yes, of course.",
    "One moment, please.",
    "Could I have your full name, please?",
    "Thank you, I am checking your order now.",
    "I am sorry, I did not catch that. Could you say it again?",
    "Good morning, this is the virtual assistant of customer service. How can I help?",
    "Your parcel was sent yesterday at 2:35 pm and should reach you tomorrow before noon.",
    "Your December bill comes to 249 dollars and 90 cents, and it is due on January 15th, 2027.",
    "I see. In that case I suggest moving the appointment to next Tuesday at ten, or to Thursday after three. Which of these suits you better?",
    "Dear customers, please note that from next Monday our customer service office changes its opening hours. On weekdays we will be available from eight in the morning until four, and on Saturdays only until noon.",
  ],
};

/** The built-in texts in `language`, or the English ones when none are written in it. */
export function builtInPresets(language: string): string[] {
  return BUILT_IN[language.toLowerCase().split("-")[0]] ?? BUILT_IN.en;
}
