import { BookmarkPlus, ListPlus, X } from "lucide-react";
import { Fragment, useMemo, useRef, useState } from "react";
import styled from "styled-components";

import type { LintContext } from "../../speech/lint";
import { PRESET_GROUPS, presetText, usablePresets } from "../../speech/presets";
import { stripTags } from "../../speech/scan";
import { spokenDocument } from "../../speech/starter";
import { useTarget } from "../../state/connection";
import { usePresets } from "../../state/presets";
import { IconButton } from "../../ui/Button";
import { Eyebrow, Mono, Scroll, Truncate } from "../../ui/layout";
import { Popover } from "../../ui/Popover";
import { Tooltip } from "../../ui/Tooltip";

const List = styled(Scroll)`
  width: 520px;
  max-height: 480px;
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

interface Props {
  /** Whether the text is a document with markup. */
  markup: boolean;
  /** The text the presets replace. */
  value: string;
  onPick: (text: string) => void;
  context: LintContext;
}

/** Texts to use with one click: the user's own and the built-in ones the model can say. */
export function PresetMenu({ markup, value, onPick, context }: Props) {
  const anchor = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const { defaultLanguage } = useTarget();
  const { saved, keep, drop } = usePresets();
  const current = (markup ? stripTags(value) : value).trim();
  const builtIn = useMemo(() => (open ? usablePresets(defaultLanguage, markup, context) : []), [open, defaultLanguage, markup, context]);

  const row = (shown: string, text: string, own: boolean) => (
    <Item key={shown} onClick={() => { onPick(text); setOpen(false); }}>
      <Truncate>{shown}</Truncate>
      <Length>{shown.length}</Length>
      {own && (
        <IconButton $variant="ghost" $size="sm" aria-label="Remove" onClick={(event) => { event.stopPropagation(); drop(shown); }}>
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
          {saved.map((text) => row(text, markup ? spokenDocument(text) : text, true))}
          {PRESET_GROUPS.filter((group) => builtIn.some((preset) => preset.group === group)).map((group) => (
            <Fragment key={group}>
              <Group>{group}</Group>
              {builtIn.filter((preset) => preset.group === group).map((preset) => row(preset.body, presetText(preset, markup), false))}
            </Fragment>
          ))}
        </List>
      </Popover>
    </>
  );
}
