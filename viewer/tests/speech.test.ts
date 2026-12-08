import { describe, expect, it } from "vitest";

import type { Capabilities } from "../shared/protocol";
import { ByteMap } from "../src/speech/bytes";
import { lint, type LintContext } from "../src/speech/lint";
import { scan, stripTags } from "../src/speech/scan";

const OPEN = '<speak xmlns="http://www.w3.org/2001/10/synthesis" xmlns:tts="urn:speech:tts:1" version="1.1" xml:lang="pl">';

function context(features: string[]): LintContext {
  const capabilities: Capabilities = { revision: "1", features: features.map((id) => ({ id, implementation: "native", detail: "" })), constraints: {} };
  return { capabilities, model: "magda", voices: ["tinfer/magda"], speakers: [], languages: ["pl"] };
}

describe("model lists", () => {
  it("rejects a value the model's manifest does not list for an attribute", () => {
    const listed = context(["ssml.speak", "tts.style", "tts.do"]);
    listed.capabilities!.constraints = {
      ssml: [
        { element: "{urn:speech:tts:1}style", attributes: { name: { enum: ["whispering"] } } },
        { element: "{urn:speech:tts:1}do", attributes: { kind: { enum: ["laughter"] } } },
      ],
    };
    const document = `${OPEN}<tts:style name="cheerful">a</tts:style><tts:style name="whispering">b</tts:style><tts:do kind="laugh"/><tts:do kind="laughter"/></speak>`;
    const messages = lint(document, listed).problems.map((problem) => problem.message);
    expect(messages).toEqual(["Model magda has no name “cheerful”. It has whispering.", "Model magda has no kind “laugh”. It has laughter."]);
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
    const result = lint(`${OPEN}<s>Raz <break time="300ms"/> dwa</s></speak>`, context(["ssml.speak", "ssml.s", "ssml.break"]));
    expect(result.problems).toEqual([]);
    expect(result.used).toEqual(["ssml.speak", "ssml.s", "ssml.break"]);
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
    const messages = lint(`${OPEN}<voice name="x"><break time="soon"/></speak>`, context(["ssml.speak", "ssml.voice", "ssml.break"])).problems.map((problem) => problem.message);
    expect(messages.some((message) => message.startsWith("Unknown voice"))).toBe(true);
    expect(messages.some((message) => message.startsWith("Invalid time"))).toBe(true);
    expect(messages.some((message) => message.startsWith("Expected </voice>"))).toBe(true);
  });

  it("matches languages by primary subtag", () => {
    const supported = lint(`${OPEN}<lang xml:lang="pl-PL">a</lang></speak>`, context(["ssml.speak", "ssml.lang"]));
    const foreign = lint(`${OPEN}<lang xml:lang="de">a</lang></speak>`, context(["ssml.speak", "ssml.lang"]));
    expect(supported.problems).toEqual([]);
    expect(foreign.problems).toHaveLength(1);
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
