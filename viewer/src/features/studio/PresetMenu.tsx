import { BookmarkPlus, ListPlus, X } from "lucide-react";
import { useRef, useState } from "react";
import styled from "styled-components";

import { builtInPresets } from "../../speech/presets";
import { stripTags } from "../../speech/scan";
import { spokenDocument } from "../../speech/starter";
import { useTarget } from "../../state/connection";
import { useDocument } from "../../state/document";
import { usePresets } from "../../state/presets";
import { IconButton } from "../../ui/Button";
import { Eyebrow, Mono, Scroll, Truncate } from "../../ui/layout";
import { Popover } from "../../ui/Popover";
import { Tooltip } from "../../ui/Tooltip";

const List = styled(Scroll)`
  width: 420px;
  max-height: 420px;
  padding: ${({ theme }) => theme.space(1.5)};
`;

const Group = styled(Eyebrow)`
  padding: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(2)};
`;

const Item = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  height: 30px;
  padding: 0 ${({ theme }) => theme.space(1)} 0 ${({ theme }) => theme.space(2)};
  border-radius: ${({ theme }) => theme.radius.sm};
  font-size: ${({ theme }) => theme.size.sm};
  cursor: pointer;
  &:hover { background: ${({ theme }) => theme.inset}; }
  & > :first-child { flex: 1; }
`;

const Length = styled(Mono)`
  color: ${({ theme }) => theme.muted};
  font-size: ${({ theme }) => theme.size.xs};
`;

/** Texts to put in the editor with one click: the user's own and the built-in ones. */
export function PresetMenu({ markup }: { markup: boolean }) {
  const anchor = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const { defaultLanguage } = useTarget();
  const document = useDocument();
  const { saved, keep, drop } = usePresets();
  const current = (markup ? stripTags(document.ssml) : document.plain).trim();

  const use = (text: string) => {
    if (markup) document.setSsml(spokenDocument(defaultLanguage, text));
    else document.setPlain(text);
    setOpen(false);
  };
  const row = (text: string, own: boolean) => (
    <Item key={text} onClick={() => use(text)}>
      <Truncate>{text}</Truncate>
      <Length>{text.length}</Length>
      {own && (
        <IconButton $variant="ghost" $size="sm" aria-label="Remove" onClick={(event) => { event.stopPropagation(); drop(text); }}>
          <X size={12} />
        </IconButton>
      )}
    </Item>
  );

  return (
    <>
      <Tooltip content="Save as preset">
        <IconButton $variant="ghost" $size="sm" aria-label="Save as preset" disabled={!current} onClick={() => keep(current)}>
          <BookmarkPlus size={13} />
        </IconButton>
      </Tooltip>
      <Tooltip content="Presets">
        <IconButton ref={anchor} $variant="ghost" $size="sm" $active={open} aria-label="Presets" onClick={() => setOpen(!open)}>
          <ListPlus size={13} />
        </IconButton>
      </Tooltip>
      <Popover anchor={anchor} open={open} onClose={() => setOpen(false)} align="end">
        <List>
          {saved.length > 0 && <Group>Saved</Group>}
          {saved.map((text) => row(text, true))}
          <Group>Built in</Group>
          {builtInPresets(defaultLanguage).map((text) => row(text, false))}
        </List>
      </Popover>
    </>
  );
}
