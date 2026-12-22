import { useEffect, useState } from "react";
import { request } from "./api";

const labels = { application: "Application", upper: "Upper-body model", lower: "Footwear model", person: "Person tracking model" };

export default function ReleaseCenter({ connected, running }) {
  const [installed, setInstalled] = useState({});
  const [available, setAvailable] = useState({});
  const [notes, setNotes] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [backup, setBackup] = useState("");

  useEffect(() => {
    if (!connected) return;
    request("/api/updates/installed").then(setInstalled).catch((error) => setMessage(error.message));
  }, [connected]);

  async function check() {
    setBusy(true);
    setMessage("Checking for updates…");
    try {
      const result = await request("/api/updates/check", { signal: AbortSignal.timeout(30000) });
      setInstalled(result.installed);
      setAvailable(result.available);
      setNotes(result.notes);
      setMessage(Object.keys(result.available).length ? "Updates available." : "All components are up to date.");
    } catch (error) {
      setAvailable({});
      setMessage(error.message);
    } finally { setBusy(false); }
  }

  async function apply(name) {
    if (!window.confirm(`Install ${labels[name]} update? Monitoring must remain stopped during installation.`)) return;
    setBusy(true);
    setMessage("Downloading and verifying the update…");
    try {
      const application = name === "application";
      const result = await request(`/api/updates/${application ? "application" : "models"}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: application ? undefined : JSON.stringify([name]),
        signal: AbortSignal.timeout(30 * 60 * 1000),
      });
      if (!application) {
        setInstalled(result);
        setAvailable((old) => Object.fromEntries(Object.entries(old).filter(([key]) => key !== name)));
      }
      setMessage(application ? result.message : "Model updated successfully.");
    } catch (error) { setMessage(error.message); } finally { setBusy(false); }
  }

  async function createBackup() {
    setBusy(true);
    setMessage("Creating a database and evidence backup…");
    try {
      const result = await request("/api/data/backup", { method: "POST", signal: AbortSignal.timeout(300000) });
      setBackup(result.filename);
      setMessage(result.message);
    } catch (error) { setMessage(error.message); } finally { setBusy(false); }
  }

  return <section className="operator-page">
    <header className="operator-heading">
      <h1 tabIndex={-1}>Software &amp; Data Management</h1>
      <p>Check available software and model releases when connected to the internet.</p>
    </header>
    <article className="operator-card">
      <h2>Software Update Center</h2>
      <div className="button-row">
        <button className="ui-button primary" disabled={!connected || busy} onClick={check}>Check for updates</button>
      </div>
      {running && <p className="field-help">Stop monitoring before applying an update.</p>}
      <table className="pie-legend-table">
        <thead><tr><th>Component</th><th>Installed</th><th>Available</th><th>Action</th></tr></thead>
        <tbody>{Object.entries(labels).map(([key, label]) => <tr key={key}>
          <td>{label}</td><td>{installed[key] || "—"}</td><td>{available[key]?.version || "—"}</td>
          <td>{available[key] && <button className="ui-button" disabled={running || busy || !available[key].compatible} onClick={() => apply(key)}>{available[key].compatible ? "Install update" : "Incompatible"}</button>}</td>
        </tr>)}</tbody>
      </table>
      {notes && <p className="field-help">{notes}</p>}
    </article>
    <article className="operator-card">
      <h2>Factory data backup</h2>
      <p className="field-help">Inspection records and violation images are retained for 30 days. Backups preserve settings and the current inspection database.</p>
      <div className="button-row">
        <button className="ui-button" disabled={!connected || running || busy} onClick={createBackup}>Create backup</button>
        {backup && <a className="ui-button" href={`/api/data/backup/${encodeURIComponent(backup)}`}>Download backup</a>}
      </div>
      <p className="field-help">Restoration is performed from the desktop launcher while the service is stopped.</p>
    </article>
    <p className="field-help" role="status">{message}</p>
  </section>;
}
