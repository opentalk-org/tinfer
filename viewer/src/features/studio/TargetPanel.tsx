import { CornerDownLeft, Search } from "lucide-react";
import { useState } from "react";
import styled from "styled-components";

import { PROVIDER, useConnection, useTarget } from "../../state/connection";
import { useDocument } from "../../state/document";
import { useRequest } from "../../state/request";
import { Badge, Count } from "../../ui/Badge";
import { Input } from "../../ui/Field";
import { Eyebrow, Mono, Row, Truncate } from "../../ui/layout";
import { Select } from "../../ui/Select";
import { Tooltip } from "../../ui/Tooltip";

const Block = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const SearchBox = styled.div`
  position: relative;
  svg { position: absolute; left: 9px; top: 8px; color: ${({ theme }) => theme.muted}; pointer-events: none; }
  input { padding-left: 28px; }
`;

const Voices = styled.div`
  display: flex;
  flex-direction: column;
  gap: 1px;
  max-height: 208px;
  overflow: auto;
  margin: 0 -${({ theme }) => theme.space(1)};
`;

const VoiceRow = styled.div<{ $on: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  flex: none;
  height: 32px;
  padding: 0 ${({ theme }) => theme.space(1.5)};
  border-radius: ${({ theme }) => theme.radius.sm};
  background: ${({ theme, $on }) => ($on ? theme.accentSoft : "transparent")};
  color: ${({ theme, $on }) => ($on ? theme.fg : theme.secondary)};
  font-weight: ${({ $on }) => ($on ? 600 : 400)};
  cursor: pointer;
  &:hover { background: ${({ theme, $on }) => ($on ? theme.accentSoft : theme.hover)}; }
  button {
    display: grid;
    place-items: center;
    width: 22px;
    height: 22px;
    margin-left: auto;
    padding: 0;
    border: 0;
    border-radius: ${({ theme }) => theme.radius.sm};
    background: transparent;
    color: ${({ theme }) => theme.muted};
    opacity: 0;
  }
  &:hover button { opacity: 1; }
  button:hover { background: ${({ theme }) => theme.raised}; color: ${({ theme }) => theme.fg}; }
`;

const Avatar = styled.span<{ $hue: number }>`
  display: grid;
  place-items: center;
  flex: none;
  width: 20px;
  height: 20px;
  border-radius: 50%;
  background: hsl(${({ $hue }) => $hue} 46% ${({ theme }) => (theme.name === "dark" ? "32%" : "82%")});
  color: hsl(${({ $hue }) => $hue} 70% ${({ theme }) => (theme.name === "dark" ? "86%" : "26%")});
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
`;

function hue(name: string): number {
  return [...name].reduce((sum, character) => (sum * 31 + character.charCodeAt(0)) % 360, 7);
}

/** Model and voice of the next request. */
export function TargetPanel() {
  const { model, voice, voices, languages, defaultLanguage } = useTarget();
  const models = useConnection((state) => state.catalog.models);
  const setModel = useConnection((state) => state.setModel);
  const setVoice = useConnection((state) => state.setVoice);
  const editor = useDocument((state) => state.editor);
  const markup = useRequest((state) => state.transport === "grpc");
  const [query, setQuery] = useState("");
  const shown = voices.filter((candidate) => candidate.toLowerCase().includes(query.toLowerCase()));
  return (
    <>
      <Block>
        <Eyebrow>Model</Eyebrow>
        <Select
          value={model}
          onChange={setModel}
          custom
          placeholder="Model id"
          options={models.map((candidate) => ({ value: candidate.id, label: <Mono>{candidate.id}</Mono>, detail: <Count>{candidate.languages.length} lang</Count> }))}
        />
        <Row $gap={1} $wrap>
          {languages.map((language) => (
            <Badge key={language} $tone={language === defaultLanguage ? "accent" : "idle"} $outline={language !== defaultLanguage}>
              {language}
            </Badge>
          ))}
        </Row>
      </Block>
      <Block>
        <Row $justify="space-between">
          <Eyebrow>Voice</Eyebrow>
          <Count>{voices.length}</Count>
        </Row>
        {voices.length > 6 && (
          <SearchBox>
            <Search size={13} />
            <Input value={query} placeholder="Search" onChange={(event) => setQuery(event.target.value)} />
          </SearchBox>
        )}
        {voices.length === 0 && <Input $mono value={voice} placeholder="Voice id" onChange={(event) => setVoice(event.target.value)} />}
        <Voices>
          {shown.map((candidate) => (
            <VoiceRow key={candidate} $on={candidate === voice} onClick={() => setVoice(candidate)}>
              <Avatar $hue={hue(candidate)}>{candidate[0]}</Avatar>
              <Truncate>{candidate}</Truncate>
              {markup && (
                <Tooltip content="Insert <voice>" side="right">
                  <button
                    aria-label={`Insert voice ${candidate}`}
                    onClick={(event) => {
                      event.stopPropagation();
                      editor?.insert(`<voice name="${PROVIDER}${candidate}">$1</voice>`);
                    }}
                  >
                    <CornerDownLeft size={12} />
                  </button>
                </Tooltip>
              )}
            </VoiceRow>
          ))}
        </Voices>
      </Block>
    </>
  );
}
