import { X } from "lucide-react";
import { useEffect, type ReactNode } from "react";
import { createPortal } from "react-dom";
import styled, { keyframes } from "styled-components";

import { IconButton } from "./Button";

const fade = keyframes`from { opacity: 0; } to { opacity: 1; }`;
const lift = keyframes`
  from { opacity: 0; transform: translateY(10px) scale(0.98); }
  to { opacity: 1; transform: none; }
`;

const Scrim = styled.div`
  position: fixed;
  inset: 0;
  z-index: 40;
  display: grid;
  place-items: center;
  background: ${({ theme }) => theme.scrim};
  backdrop-filter: blur(3px);
  animation: ${fade} 140ms ease-out;
`;

const Sheet = styled.div<{ $width: number }>`
  display: flex;
  flex-direction: column;
  width: min(${({ $width }) => $width}px, calc(100vw - 48px));
  max-height: calc(100vh - 64px);
  background: ${({ theme }) => theme.surface};
  border: 1px solid ${({ theme }) => theme.strong};
  border-radius: ${({ theme }) => theme.radius.lg};
  box-shadow: ${({ theme }) => theme.shadow};
  animation: ${lift} 200ms ${({ theme }) => theme.ease};
`;

const Head = styled.header`
  display: flex;
  align-items: flex-start;
  gap: ${({ theme }) => theme.space(3)};
  padding: ${({ theme }) => theme.space(4)} ${({ theme }) => theme.space(4)} ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(5)};
  h2 { margin: 0; font-size: ${({ theme }) => theme.size.lg}; font-weight: 600; }
  p { margin: 2px 0 0; color: ${({ theme }) => theme.muted}; font-size: ${({ theme }) => theme.size.sm}; }
  & > div { flex: 1; min-width: 0; }
`;

const Body = styled.div`
  padding: 0 ${({ theme }) => theme.space(5)} ${({ theme }) => theme.space(5)};
  overflow: auto;
`;

const Foot = styled.footer`
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(5)};
  border-top: 1px solid ${({ theme }) => theme.line};
`;

interface Props {
  title: string;
  subtitle?: ReactNode;
  width?: number;
  onClose: () => void;
  footer?: ReactNode;
  children: ReactNode;
}

export function Dialog({ title, subtitle, width, onClose, footer, children }: Props) {
  useEffect(() => {
    const escape = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [onClose]);
  return createPortal(
    <Scrim onPointerDown={(event) => event.target === event.currentTarget && onClose()}>
      <Sheet $width={width ?? 520} role="dialog" aria-label={title}>
        <Head>
          <div>
            <h2>{title}</h2>
            {subtitle && <p>{subtitle}</p>}
          </div>
          <IconButton $variant="ghost" $size="sm" aria-label="Close" onClick={onClose}>
            <X size={14} />
          </IconButton>
        </Head>
        <Body>{children}</Body>
        {footer && <Foot>{footer}</Foot>}
      </Sheet>
    </Scrim>,
    document.body,
  );
}
