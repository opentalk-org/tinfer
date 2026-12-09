import { describe, expect, it } from "vitest";

import type { Capabilities } from "../shared/protocol";
import { ByteMap } from "../src/speech/bytes";
import { lint, type LintContext } from "../src/speech/lint";
import { builtInPresets, presetText } from "../src/speech/presets";
import { scan, stripTags } from "../src/speech/scan";

const OPEN = '<speak xml:lang="pl">';

const LANGUAGE = { type: "string", pattern: "^([pP][lL](-[A-Za-z0-9]{1,8})*)$" };

/** A manifest element as the server lists it. */
function listed(element: string, attributes: Record<string, object>, required: string[] = [], feature = "") {
  return { element, attributes, required_attributes: required, any_of_attributes: [], content: "mixed", feature };
}

const SPEAK = listed("speak", { "xml:lang": LANGUAGE });

function context(features: string[], elements: object[] = []): LintContext {
  const capabilities = { revision: "1", features: features.map((id) => ({ id, implementation: "native", detail: "" })), constraints: { ssml: [SPEAK, ...elements] } } as unknown as Capabilities;
  return { capabilities, model: "magda", speakers: ["anna"] };
}

describe("model lists", () => {
  it("rejects a value the model's manifest does not list for an attribute", () => {
    const elements = [listed("style", { name: { enum: ["whispering"] } }, ["name"]), listed("do", { kind: { enum: ["laughter"] } }, ["kind"])];
    const document = `${OPEN}<style name="cheerful">a</style><style name="whispering">b</style><do kind="laugh"/><do kind="laughter"/></speak>`;
    const messages = lint(document, context(["ssml.speak", "tts.style", "tts.do"], elements)).problems.map((problem) => problem.message);
    expect(messages).toEqual(["Model magda has no name “cheerful”. It has whispering.", "Model magda has no kind “laugh”. It has laughter."]);
  });

  it("takes what an element accepts from the manifest alone", () => {
    const elements = [listed("style", { name: { enum: ["whispering"] } }, ["name"]), listed("hum", { tune: { enum: ["low"] } }, ["tune"], "vendor.hum")];
    const document = `${OPEN}<style prompt="softly">a</style><hum/></speak>`;
    const messages = lint(document, context(["ssml.speak", "tts.style", "vendor.hum"], elements)).problems.map((problem) => problem.message);
    expect(messages).toEqual(["Model magda does not take prompt on <style>.", "<style> needs the attribute name.", "<hum> needs the attribute tune."]);
  });
});

describe("scan", () => {
  it("reports tags and attribute positions", () => {
    const text = '<a x="1"><b/></a>';
    const { tags } = scan(text);
    expect(tags.map((tag) => `${tag.kind}:${tag.name}`)).toEqual(["open:a", "empty:b", "close:a"]);
    expect(text.slice(tags[0].attributes[0].valueFrom, tags[0].attributes[0].valueTo)).toBe("1");
  });

  it("reports a tag that never closes", () => {
    expect(scan("<a><b ").broken).toEqual([{ from: 3, to: 6 }]);
  });

  it("strips tags and decodes entities", () => {
    expect(stripTags("<s>Tom &amp; <b>Jerry</b></s>")).toBe("Tom & Jerry");
  });
});

describe("lint", () => {
  it("accepts a document that uses supported features", () => {
    const result = lint(`${OPEN}Raz <break time="300ms"/> dwa</speak>`, context(["ssml.speak", "ssml.break"]));
    expect(result.problems).toEqual([]);
    expect(result.used).toEqual(["ssml.speak", "ssml.break"]);
  });

  it("flags a feature the model lacks, on the attribute that needs it", () => {
    const text = `${OPEN}<prosody pitch="+2st">a</prosody></speak>`;
    const [problem] = lint(text, context(["ssml.speak"])).problems;
    expect(problem.feature).toBe("ssml.prosody.pitch");
    expect(text.slice(problem.from, problem.to)).toBe('pitch="+2st"');
  });

  it("treats a bare break as a strength break", () => {
    expect(lint(`${OPEN}<break/></speak>`, context(["ssml.speak", "ssml.break.strength"])).used).toContain("ssml.break.strength");
  });

  it("rejects bad values, unknown voices and unbalanced tags", () => {
    const elements = [
      listed("voice", { name: { enum: ["tinfer/magda"] } }, ["name"]),
      listed("break", { time: { type: "string", pattern: "^[0-9]+(\\.[0-9]+)?(ms|s)$" } }),
    ];
    const check = (body: string) => lint(`${OPEN}${body}</speak>`, context(["ssml.speak", "ssml.voice", "ssml.break"], elements)).problems.map((problem) => problem.message);
    expect(check('<voice name="x"><break time="soon"/>')).toEqual([
      "Model magda has no name “x”. It has anna, tinfer/magda.",
      "Invalid time “soon”: expected a time such as 300ms or 1.5s.",
      "Expected </voice> here.",
      "<speak> is never closed.",
    ]);
    expect(check('<voice name="anna">a</voice><voice name="tinfer/magda">b</voice>')).toEqual([]);
  });

  it("matches languages as the manifest's pattern does", () => {
    const elements = [listed("lang", { "xml:lang": LANGUAGE })];
    const supported = lint(`${OPEN}<lang xml:lang="pl-PL">a</lang></speak>`, context(["ssml.speak", "ssml.lang"], elements));
    const foreign = lint(`${OPEN}<lang xml:lang="de">a</lang></speak>`, context(["ssml.speak", "ssml.lang"], elements));
    expect(supported.problems).toEqual([]);
    expect(foreign.problems.map((problem) => problem.message)).toEqual(["Invalid xml:lang “de”: expected a language the model speaks."]);
  });
});

describe("ByteMap", () => {
  it("maps UTF-8 byte offsets to string indices", () => {
    const text = "aż😀b";
    const map = new ByteMap(text);
    expect(map.byteLength).toBe(8);
    expect(map.index(3)).toBe(2);
    expect(map.index(7)).toBe(4);
    expect(map.byte(4)).toBe(7);
  });
});

describe("built-in presets", () => {
  it("are documents the profile accepts", () => {
    const offline: LintContext = { capabilities: null, model: "", speakers: [] };
    for (const language of ["pl", "en"]) {
      const presets = builtInPresets(language);
      expect(presets.length).toBeGreaterThanOrEqual(50);
      for (const preset of presets) expect(lint(presetText(preset, true), offline).problems, preset.body).toEqual([]);
    }
  });
});

describe("elements without content", () => {
  it("need no closing slash", () => {
    const document = '<speak>a<break time="1s">b<mark name="m"><do kind="laughter">c</speak>';
    expect(scan(document).tags.map((tag) => tag.kind)).toEqual(["open", "empty", "empty", "empty", "close"]);
    expect(lint(document, { capabilities: null, model: "", speakers: [] }).problems).toEqual([]);
  });
});
