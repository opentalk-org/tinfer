import { ChevronRight } from "lucide-react";
import { useState, type ReactNode } from "react";
import styled from "styled-components";

const Wrap = styled.section`
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const Head = styled.button<{ $open: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  width: 100%;
  height: 36px;
  padding: 0 ${({ theme }) => theme.space(3)};
  border: 0;
  background: transparent;
  font-size: ${({ theme }) => theme.size.md};
  font-weight: 600;
  text-align: left;
  & > svg:first-child {
    color: ${({ theme }) => theme.muted};
    transform: rotate(${({ $open }) => ($open ? "90deg" : "0")});
    transition: transform 140ms ${({ theme }) => theme.ease};
  }
  &:hover > svg:first-child { color: ${({ theme }) => theme.fg}; }
`;

const Extra = styled.span`
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  font-weight: 400;
`;

const Body = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(3)};
  padding: ${({ theme }) => theme.space(1)} ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
`;

interface Props {
  title: string;
  /** Shown on the right of the heading, e.g. a summary of what is set inside. */
  extra?: ReactNode;
  defaultOpen?: boolean;
  children: ReactNode;
}

export function Section({ title, extra, defaultOpen, children }: Props) {
  const [open, setOpen] = useState(defaultOpen ?? true);
  return (
    <Wrap>
      <Head type="button" $open={open} aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronRight size={14} />
        {title}
        <Extra>{extra}</Extra>
      </Head>
      {open && <Body>{children}</Body>}
    </Wrap>
  );
}
