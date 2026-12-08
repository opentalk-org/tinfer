import { Search } from "lucide-react";
import { useState } from "react";
import styled from "styled-components";

import { GROUPS } from "../../speech/elements";
import { profile, type Element } from "../../speech/profile";
import { SUPPORT_TONE, supportOf, type Support } from "../../speech/features";
import { useTarget } from "../../state/connection";
import { useDocument } from "../../state/document";
import { useRequest } from "../../state/request";
import { Badge, Dot } from "../../ui/Badge";
import { Input } from "../../ui/Field";
import { Eyebrow, Mono, Row, Scroll } from "../../ui/layout";
import { Tooltip } from "../../ui/Tooltip";

const Wrap = styled.div<{ $off: boolean }>`
  display: flex;
  flex-direction: column;
  flex: 1;
  min-height: 0;
  opacity: ${({ $off }) => ($off ? 0.4 : 1)};
  pointer-events: ${({ $off }) => ($off ? "none" : "auto")};
  transition: opacity 160ms;
`;

const Head = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(2)};
`;

const SearchBox = styled.div`
  position: relative;
  svg { position: absolute; left: 9px; top: 8px; color: ${({ theme }) => theme.muted}; pointer-events: none; }
  input { padding-left: 28px; }
`;

const GroupName = styled.div`
  padding: ${({ theme }) => theme.space(2.5)} ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(1)};
  font-size: ${({ theme }) => theme.size.xs};
  font-weight: 600;
  color: ${({ theme }) => theme.disabled};
`;

const Item = styled.button<{ $off: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  flex: 1;
  min-width: 0;
  margin: 0 ${({ theme }) => theme.space(1.5)};
  height: 28px;
  padding: 0 ${({ theme }) => theme.space(1.5)};
  border: 0;
  border-radius: ${({ theme }) => theme.radius.sm};
  background: transparent;
  text-align: left;
  color: ${({ theme, $off }) => ($off ? theme.disabled : theme.fg)};
  & > span:last-child { margin-left: auto; color: ${({ theme }) => theme.muted}; font-size: ${({ theme }) => theme.size.sm}; white-space: nowrap; }
  &:hover { background: ${({ theme }) => theme.hover}; }
`;

const Tag = styled(Mono)<{ $off: boolean }>`
  font-weight: 500;
  text-decoration: ${({ $off }) => ($off ? "line-through" : "none")};
  text-decoration-color: ${({ theme }) => theme.bad};
`;

const Attributes = styled.div`
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin-top: 5px;
  font-family: ${({ theme }) => theme.font.mono};
  font-size: ${({ theme }) => theme.size.xs};
  div { display: flex; align-items: center; gap: 6px; }
`;

/** The worst support among an element's own feature and those of its attributes. */
function elementSupport(element: Element, lookup: (feature: string) => Support): Support {
  const features = element.name === "prosody" ? element.attributes.map((attribute) => attribute.feature!) : [element.feature];
  const supports = features.map(lookup);
  if (supports.every((support) => support === "unsupported")) return "unsupported";
  return supports.find((support) => support !== "unsupported") ?? "unknown";
}

function Card({ element, lookup }: { element: Element; lookup: (feature: string) => Support }) {
  return (
    <div>
      <b>{element.title}</b>
      <Attributes>
        {element.attributes.map((attribute) => (
          <div key={attribute.name}>
            <Dot $size={6} $tone={SUPPORT_TONE[lookup(attribute.feature ?? element.feature)]} />
            {attribute.name}
            {attribute.required && <span style={{ opacity: 0.6 }}>required</span>}
          </div>
        ))}
      </Attributes>
    </div>
  );
}

/** Every element of the profile, marked with what the selected model supports. Click to insert. */
export function Palette() {
  const { capabilities } = useTarget();
  const editor = useDocument((state) => state.editor);
  const markup = useRequest((state) => state.transport === "grpc");
  const [query, setQuery] = useState("");
  const lookup = (feature: string) => supportOf(capabilities, feature).support;
  const elements = [...profile(capabilities).values()];
  const shown = elements.filter((element) => `${element.name} ${element.title}`.toLowerCase().includes(query.toLowerCase()));
  const supported = elements.filter((element) => elementSupport(element, lookup) !== "unsupported").length;
  return (
    <Wrap $off={!markup}>
      <Head>
        <Row $justify="space-between">
          <Eyebrow>Markup</Eyebrow>
          {capabilities && <Badge $tone="good">{supported} / {elements.length}</Badge>}
        </Row>
        <SearchBox>
          <Search size={13} />
          <Input value={query} placeholder="Search" onChange={(event) => setQuery(event.target.value)} />
        </SearchBox>
      </Head>
      <Scroll style={{ flex: 1, paddingBottom: 8 }}>
        {GROUPS.map((group) => {
          const items = shown.filter((element) => element.group === group);
          if (items.length === 0) return null;
          return (
            <div key={group}>
              <GroupName>{group}</GroupName>
              {items.map((element) => {
                const support = elementSupport(element, lookup);
                return (
                  <Tooltip key={element.name} block side="right" content={<Card element={element} lookup={lookup} />}>
                    <Item $off={support === "unsupported"} onClick={() => editor?.insert(element.snippet)}>
                      <Dot $tone={SUPPORT_TONE[support]} />
                      <Tag $off={support === "unsupported"}>{element.name}</Tag>
                      <span>{element.title}</span>
                    </Item>
                  </Tooltip>
                );
              })}
            </div>
          );
        })}
      </Scroll>
    </Wrap>
  );
}
