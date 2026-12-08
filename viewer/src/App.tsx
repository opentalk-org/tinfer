import { useEffect } from "react";
import styled, { ThemeProvider } from "styled-components";

import { CallsView } from "./features/calls/CallsView";
import { ModelsView } from "./features/models/ModelsView";
import { ConnectionForm } from "./features/shell/ConnectionForm";
import { TopBar } from "./features/shell/TopBar";
import { Welcome } from "./features/shell/Welcome";
import { Studio } from "./features/studio/Studio";
import { starterDocument, STARTER_TEXT } from "./speech/starter";
import { useConnection } from "./state/connection";
import { useDocument } from "./state/document";
import { useUi } from "./state/ui";
import { GlobalStyle } from "./theme/GlobalStyle";
import { themes } from "./theme/tokens";
import { Dialog } from "./ui/Dialog";
import { Toasts } from "./ui/Toast";

const Frame = styled.div`
  display: flex;
  flex-direction: column;
  height: 100%;
`;

const Body = styled.div`
  flex: 1;
  min-height: 0;
`;

/** A first session starts with a document in the model's language instead of an empty editor. */
function useStarter(): void {
  const status = useConnection((state) => state.status);
  const model = useConnection((state) => state.model);
  useEffect(() => {
    if (status !== "connected") return;
    const language = useConnection.getState().catalog.models.find((candidate) => candidate.id === model)?.defaultLanguage ?? "en-US";
    const document = useDocument.getState();
    if (!document.ssml.trim()) document.setSsml(starterDocument(language));
    if (!document.plain.trim()) document.setPlain(STARTER_TEXT[language.toLowerCase().split("-")[0]] ?? STARTER_TEXT.en);
  }, [status, model]);
}

export function App() {
  const theme = useUi((state) => state.theme);
  const view = useUi((state) => state.view);
  const connectionOpen = useUi((state) => state.connectionOpen);
  const setConnectionOpen = useUi((state) => state.setConnectionOpen);
  const status = useConnection((state) => state.status);
  const entered = useConnection((state) => state.probe !== null && (state.probe.grpc.ok || state.probe.http.ok));
  useStarter();
  return (
    <ThemeProvider theme={themes[theme]}>
      <GlobalStyle />
      {entered && status !== "idle" ? (
        <Frame>
          <TopBar />
          <Body>{view === "studio" ? <Studio /> : view === "calls" ? <CallsView /> : <ModelsView />}</Body>
        </Frame>
      ) : (
        <Welcome />
      )}
      {connectionOpen && (
        <Dialog title="Server" width={460} onClose={() => setConnectionOpen(false)}>
          <ConnectionForm onConnected={() => setConnectionOpen(false)} />
        </Dialog>
      )}
      <Toasts />
    </ThemeProvider>
  );
}
