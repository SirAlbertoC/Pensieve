// WhisperTray - launcher leggero con icona nella System Tray per faster-whisper (app.py).
// Compilazione: build_tray.bat (csc.exe incluso in Windows, .NET Framework 4).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("WhisperTray")]
[assembly: System.Reflection.AssemblyDescription("Tray launcher per faster-whisper")]

namespace WhisperTray
{
    internal enum ServerState { Starting, Ready, Error }

    internal static class Program
    {
        internal const string Url = "http://localhost:8000";

        [STAThread]
        private static void Main()
        {
            bool created;
            using (Mutex mutex = new Mutex(true, "Local\\WhisperTray.SingleInstance", out created))
            {
                if (!created)
                {
                    OpenBrowser();
                    return;
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                using (TrayContext ctx = new TrayContext())
                {
                    Application.Run(ctx);
                }
                GC.KeepAlive(mutex);
            }
        }

        internal static void OpenBrowser()
        {
            try
            {
                Process.Start(new ProcessStartInfo(Url) { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Impossibile aprire il browser: " + ex.Message, "Faster-Whisper",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }

    internal sealed class TrayContext : ApplicationContext
    {
        private const int Port = 8000;
        private const int StartupTimeoutSeconds = 30;

        private readonly string baseDir;
        private readonly string pythonExe;
        private readonly string appPy;
        private readonly string logPath;

        private readonly NotifyIcon tray;
        private readonly System.Windows.Forms.Timer timer;
        private readonly Icon iconGreen, iconOrange, iconRed;
        private readonly SynchronizationContext ui;

        private Process server;
        private StreamWriter logWriter;
        private readonly object logLock = new object();
        private ServerState state = ServerState.Starting;
        private DateTime startedAt;
        private bool timeoutNotified;
        private bool healthBusy;
        private bool stopping;   // true durante riavvio/uscita: non segnalare l'uscita del server come errore
        private bool errorShown;
        private Process ollamaProc;

        public TrayContext()
        {
            baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string exeDir = Path.GetDirectoryName(Application.ExecutablePath);
            if (!string.IsNullOrEmpty(exeDir)) baseDir = exeDir;
            pythonExe = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
            appPy = Path.Combine(baseDir, "app.py");
            logPath = Path.Combine(baseDir, "whisper_server.log");
            ui = SynchronizationContext.Current ?? new WindowsFormsSynchronizationContext();

            iconGreen = MakeIcon(Color.FromArgb(46, 170, 80));
            iconOrange = MakeIcon(Color.FromArgb(240, 150, 20));
            iconRed = MakeIcon(Color.FromArgb(210, 45, 45));

            ContextMenuStrip menu = new ContextMenuStrip();
            ToolStripMenuItem open = new ToolStripMenuItem("Apri interfaccia web (localhost:8000)");
            open.Font = new Font(open.Font, FontStyle.Bold);
            open.Click += delegate { Program.OpenBrowser(); };
            ToolStripMenuItem restart = new ToolStripMenuItem("Riavvia server");
            restart.Click += delegate { RestartServer(); };
            ToolStripMenuItem openLog = new ToolStripMenuItem("Apri log server (whisper_server.log)");
            openLog.Click += delegate { OpenLog(); };
            ToolStripMenuItem openDir = new ToolStripMenuItem("Apri cartella progetto");
            openDir.Click += delegate { OpenFolder(); };
            ToolStripMenuItem exit = new ToolStripMenuItem("Esci");
            exit.Click += delegate { ExitApp(); };
            menu.Items.Add(open);
            menu.Items.Add(restart);
            menu.Items.Add(openLog);
            menu.Items.Add(openDir);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(exit);

            tray = new NotifyIcon();
            tray.ContextMenuStrip = menu;
            tray.Icon = iconOrange;
            tray.Text = "Faster-Whisper: Avvio...";
            tray.Visible = true;
            tray.DoubleClick += delegate { Program.OpenBrowser(); };

            timer = new System.Windows.Forms.Timer();
            timer.Interval = 1000;
            timer.Tick += OnTick;

            ThreadPool.QueueUserWorkItem(delegate { EnsureOllama(); });

            if (CheckFiles())
            {
                StartServer();
            }
            else
            {
                SetState(ServerState.Error, "Faster-Whisper: Errore (file mancanti)");
            }
        }

        // ---------------------------------------------------------------- icona

        private static Icon MakeIcon(Color color)
        {
            using (Bitmap bmp = new Bitmap(32, 32))
            {
                using (Graphics g = Graphics.FromImage(bmp))
                {
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    g.Clear(Color.Transparent);
                    using (SolidBrush bg = new SolidBrush(color))
                        g.FillEllipse(bg, 0, 0, 31, 31);
                    using (SolidBrush white = new SolidBrush(Color.White))
                    using (Pen pen = new Pen(Color.White, 2.4f))
                    {
                        // capsula del microfono
                        using (GraphicsPath cap = new GraphicsPath())
                        {
                            cap.AddArc(11, 5, 10, 10, 180, 180);
                            cap.AddLine(21, 10, 21, 15);
                            cap.AddArc(11, 11, 10, 10, 0, 180);
                            cap.CloseFigure();
                            g.FillPath(white, cap);
                        }
                        // supporto a U, asta e base
                        g.DrawArc(pen, 8, 8, 16, 14, 0, 180);
                        g.DrawLine(pen, 16, 22, 16, 26);
                        g.DrawLine(pen, 11, 26, 21, 26);
                    }
                }
                IntPtr h = bmp.GetHicon();
                try
                {
                    using (Icon tmp = Icon.FromHandle(h))
                        return (Icon)tmp.Clone();
                }
                finally
                {
                    DestroyIcon(h);
                }
            }
        }

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool DestroyIcon(IntPtr hIcon);

        // ---------------------------------------------------------------- stato

        private void SetState(ServerState s, string tooltip)
        {
            state = s;
            tray.Icon = s == ServerState.Ready ? iconGreen : (s == ServerState.Error ? iconRed : iconOrange);
            if (tooltip.Length > 63) tooltip = tooltip.Substring(0, 63);
            tray.Text = tooltip;
        }

        private bool CheckFiles()
        {
            List<string> missing = new List<string>();
            if (!File.Exists(pythonExe)) missing.Add(".venv\\Scripts\\python.exe");
            if (!File.Exists(appPy)) missing.Add("app.py");
            if (missing.Count == 0) return true;
            MessageBox.Show(
                "Impossibile avviare Faster-Whisper: file mancanti nella cartella\n" + baseDir + "\n\n- " +
                string.Join("\n- ", missing.ToArray()) +
                "\n\nCrea l'ambiente virtuale (py -3.13 -m venv .venv) e installa le dipendenze come descritto nel README.",
                "Faster-Whisper - File mancanti", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return false;
        }

        // ---------------------------------------------------------------- Ollama

        private static bool HttpOk(string url, int timeoutMs)
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                req.Timeout = timeoutMs;
                req.ReadWriteTimeout = timeoutMs;
                req.Proxy = null;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                    return (int)resp.StatusCode >= 200 && (int)resp.StatusCode < 300;
            }
            catch (Exception)
            {
                return false;
            }
        }

        private static string HttpGet(string url, int timeoutMs)
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                req.Timeout = timeoutMs;
                req.ReadWriteTimeout = timeoutMs;
                req.Proxy = null;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader r = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    return r.ReadToEnd();
            }
            catch (Exception)
            {
                return null;
            }
        }

        private void EnsureOllama()
        {
            if (HttpOk("http://127.0.0.1:11434", 1500)) return;
            string exe = FindOllama();
            if (exe == null) return;
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(exe, "serve");
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                ollamaProc = Process.Start(psi);
            }
            catch (Exception)
            {
                // Ollama e' facoltativo: senza, la trascrizione funziona comunque.
            }
        }

        private static string FindOllama()
        {
            string local = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            if (!string.IsNullOrEmpty(local))
            {
                string p = Path.Combine(local, "Programs", "Ollama", "ollama.exe");
                if (File.Exists(p)) return p;
            }
            string path = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in path.Split(';'))
            {
                if (dir.Trim().Length == 0) continue;
                try
                {
                    string p = Path.Combine(dir.Trim().Trim('"'), "ollama.exe");
                    if (File.Exists(p)) return p;
                }
                catch (ArgumentException) { }
            }
            return null;
        }

        // ---------------------------------------------------------------- server

        private static bool PortInUse()
        {
            using (TcpClient c = new TcpClient())
            {
                try
                {
                    IAsyncResult ar = c.BeginConnect("127.0.0.1", Port, null, null);
                    if (ar.AsyncWaitHandle.WaitOne(500) && c.Connected)
                    {
                        c.EndConnect(ar);
                        return true;
                    }
                    return false;
                }
                catch (Exception)
                {
                    return false;
                }
            }
        }

        private void StartServer()
        {
            timer.Stop();
            errorShown = false;
            timeoutNotified = false;
            stopping = false;
            SetState(ServerState.Starting, "Faster-Whisper: Avvio...");

            if (PortInUse())
            {
                string detail = "La porta " + Port + " e' gia' occupata da un altro processo.\n" +
                    "Chiudi l'altro programma (o un vecchio server faster-whisper) e scegli \"Riavvia server\".";
                SetState(ServerState.Error, "Faster-Whisper: Errore (porta occupata)");
                ShowError(detail);
                return;
            }

            try
            {
                lock (logLock)
                {
                    if (logWriter != null) { logWriter.Dispose(); logWriter = null; }
                    FileStream fs = new FileStream(logPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite);
                    logWriter = new StreamWriter(fs, new UTF8Encoding(false));
                    logWriter.AutoFlush = true;
                }

                ProcessStartInfo psi = new ProcessStartInfo(pythonExe, "app.py");
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                psi.StandardErrorEncoding = Encoding.UTF8;
                psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";

                Process p = new Process();
                p.StartInfo = psi;
                p.OutputDataReceived += OnServerOutput;
                p.ErrorDataReceived += OnServerOutput;
                p.EnableRaisingEvents = true;
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                server = p;
                startedAt = DateTime.UtcNow;
                timer.Start();
            }
            catch (Exception ex)
            {
                SetState(ServerState.Error, "Faster-Whisper: Errore");
                ShowError("Impossibile avviare app.py: " + ex.Message);
            }
        }

        private void OnServerOutput(object sender, DataReceivedEventArgs e)
        {
            if (e.Data == null) return;
            lock (logLock)
            {
                if (logWriter == null) return;
                try { logWriter.WriteLine(e.Data); } catch (Exception) { }
            }
        }

        private void OnTick(object sender, EventArgs e)
        {
            Process p = server;
            if (p == null || stopping) return;

            bool exited;
            try { exited = p.HasExited; } catch (Exception) { exited = true; }
            if (exited)
            {
                timer.Stop();
                int code = 0;
                try { code = p.ExitCode; } catch (Exception) { }
                SetState(ServerState.Error, "Faster-Whisper: Errore");
                ShowError("Il server app.py si e' arrestato (codice di uscita " + code + ").");
                return;
            }

            if (state == ServerState.Ready)
            {
                // Controllo periodico: se /health smette di rispondere, torna a "avvio" finche' non risponde.
                CheckHealthAsync();
                return;
            }

            if (state == ServerState.Starting)
            {
                if (!timeoutNotified && (DateTime.UtcNow - startedAt).TotalSeconds > StartupTimeoutSeconds)
                {
                    timeoutNotified = true;
                    tray.ShowBalloonTip(5000, "Faster-Whisper",
                        "Il caricamento del modello richiede piu' di " + StartupTimeoutSeconds +
                        " secondi. Il server e' ancora in avvio; controlla il log se non si completa.",
                        ToolTipIcon.Warning);
                }
                CheckHealthAsync();
            }
        }

        private void CheckHealthAsync()
        {
            if (healthBusy) return;
            healthBusy = true;
            Process target = server;
            ThreadPool.QueueUserWorkItem(delegate
            {
                string body = HttpGet("http://127.0.0.1:" + Port + "/health", 2000);
                bool ok = body != null && body.IndexOf("\"status\":\"ok\"", StringComparison.Ordinal) >= 0;
                ui.Post(delegate
                {
                    healthBusy = false;
                    if (stopping || target != server) return;
                    if (ok && state != ServerState.Ready)
                    {
                        SetState(ServerState.Ready, "Faster-Whisper: Attivo su :" + Port);
                        Program.OpenBrowser();
                    }
                }, null);
            });
        }

        private string LastLogLines(int count)
        {
            try
            {
                using (FileStream fs = new FileStream(logPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (StreamReader r = new StreamReader(fs, Encoding.UTF8))
                {
                    Queue<string> q = new Queue<string>();
                    string line;
                    while ((line = r.ReadLine()) != null)
                    {
                        if (line.Trim().Length == 0) continue;
                        q.Enqueue(line);
                        if (q.Count > count) q.Dequeue();
                    }
                    return q.Count == 0 ? "(il log e' vuoto)" : string.Join("\n", q.ToArray());
                }
            }
            catch (Exception)
            {
                return "(log non disponibile)";
            }
        }

        private void ShowError(string message)
        {
            if (errorShown) return;
            errorShown = true;
            MessageBox.Show(message + "\n\nUltime righe di whisper_server.log:\n\n" + LastLogLines(15),
                "Faster-Whisper - Errore", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }

        private void KillServerTree()
        {
            Process p = server;
            server = null;
            if (p == null) return;
            try
            {
                if (!p.HasExited)
                {
                    ProcessStartInfo psi = new ProcessStartInfo("taskkill.exe", "/PID " + p.Id + " /T /F");
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.WindowStyle = ProcessWindowStyle.Hidden;
                    using (Process k = Process.Start(psi))
                        k.WaitForExit(10000);
                    if (!p.WaitForExit(10000))
                    {
                        try { p.Kill(); } catch (Exception) { }
                    }
                }
            }
            catch (Exception) { }
            try { p.CancelOutputRead(); p.CancelErrorRead(); } catch (Exception) { }
            p.Dispose();

            // attende che la porta venga rilasciata
            for (int i = 0; i < 20 && PortInUse(); i++) Thread.Sleep(250);

            lock (logLock)
            {
                if (logWriter != null) { logWriter.Dispose(); logWriter = null; }
            }
        }

        private void RestartServer()
        {
            if (!CheckFiles())
            {
                SetState(ServerState.Error, "Faster-Whisper: Errore (file mancanti)");
                return;
            }
            stopping = true;
            timer.Stop();
            SetState(ServerState.Starting, "Faster-Whisper: Riavvio...");
            Cursor old = Cursor.Current;
            Cursor.Current = Cursors.WaitCursor;
            try { KillServerTree(); }
            finally { Cursor.Current = old; }
            StartServer();
        }

        // ---------------------------------------------------------------- menu

        private void OpenLog()
        {
            if (!File.Exists(logPath))
            {
                MessageBox.Show("Il file whisper_server.log non esiste ancora.", "Faster-Whisper",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                Process.Start(new ProcessStartInfo("notepad.exe", "\"" + logPath + "\"") { UseShellExecute = false });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Impossibile aprire il log: " + ex.Message, "Faster-Whisper",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void OpenFolder()
        {
            try
            {
                Process.Start(new ProcessStartInfo("explorer.exe", "\"" + baseDir + "\"") { UseShellExecute = false });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Impossibile aprire la cartella: " + ex.Message, "Faster-Whisper",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void ExitApp()
        {
            stopping = true;
            timer.Stop();
            tray.Text = "Faster-Whisper: Chiusura...";
            KillServerTree();
            tray.Visible = false;
            tray.Dispose();
            ExitThread();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                timer.Dispose();
                iconGreen.Dispose();
                iconOrange.Dispose();
                iconRed.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
