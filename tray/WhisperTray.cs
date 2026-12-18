// WhisperTray - lightweight Windows System Tray launcher for Pensieve (app.py).
// Build: build_tray.bat (uses Windows built-in .NET Framework 4 csc.exe).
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
[assembly: System.Reflection.AssemblyDescription("Windows System Tray launcher for Pensieve")]

namespace WhisperTray
{
    internal enum ServerState { Starting, Ready, Error }

    internal static class Program
    {
        internal const string AppName = "Pensieve";
        internal const int Port = 8000;
        internal const string Url = "http://localhost:8000";
        internal const string ManualUrl = "http://localhost:8000/?autostart=0";

        [STAThread]
        private static void Main()
        {
            Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
            Application.ThreadException += delegate(object sender, ThreadExceptionEventArgs e)
            {
                ShowFatalError(e.Exception);
            };
            AppDomain.CurrentDomain.UnhandledException += delegate(object sender, UnhandledExceptionEventArgs e)
            {
                ShowFatalError(e.ExceptionObject as Exception);
            };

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
            OpenBrowser(Url);
        }

        internal static void OpenBrowser(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Unable to open the browser: " + ex.Message, AppName,
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private static void ShowFatalError(Exception ex)
        {
            try
            {
                string detail = ex != null ? ex.Message : "Unknown error";
                MessageBox.Show("Unexpected error in " + AppName + " tray launcher:\n\n" + detail,
                    AppName + " - Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            catch (Exception)
            {
            }
        }
    }

    internal sealed class TrayContext : ApplicationContext
    {
        private const int StartupTimeoutSeconds = 30;
        private const int ReadyHealthIntervalTicks = 5;

        private readonly string baseDir;
        private readonly string pythonExe;
        private readonly string appPy;
        private readonly string logPath;

        private readonly ContextMenuStrip menu;
        private readonly Font boldMenuFont;
        private readonly NotifyIcon tray;
        private readonly System.Windows.Forms.Timer timer;
        private readonly Icon iconGreen, iconOrange, iconRed;
        private readonly SynchronizationContext ui;

        private Process server;
        private StreamWriter logWriter;
        private readonly object logLock = new object();
        private ServerState state = ServerState.Starting;
        private DateTime startedAt;
        private int readyTickCount;
        private bool browserOpened;
        private bool timeoutNotified;
        private bool healthBusy;
        private bool stopping;   // true during restart/exit: do not report server exit as an error
        private bool exiting;
        private bool disposed;
        private bool errorShown;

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

            menu = new ContextMenuStrip();
            ToolStripMenuItem open = new ToolStripMenuItem("Open Pensieve (localhost:" + Program.Port + ")");
            boldMenuFont = new Font(open.Font, FontStyle.Bold);
            open.Font = boldMenuFont;
            open.Click += delegate { Program.OpenBrowser(); };

            ToolStripMenuItem openManual = new ToolStripMenuItem("Open without auto-start");
            openManual.Click += delegate { Program.OpenBrowser(Program.ManualUrl); };

            ToolStripMenuItem restart = new ToolStripMenuItem("Restart server");
            restart.Click += delegate { RestartServer(); };

            ToolStripMenuItem openLog = new ToolStripMenuItem("Open server log (whisper_server.log)");
            openLog.Click += delegate { OpenLog(); };

            ToolStripMenuItem openDir = new ToolStripMenuItem("Open project folder");
            openDir.Click += delegate { OpenFolder(); };

            ToolStripMenuItem exit = new ToolStripMenuItem("Exit");
            exit.Click += delegate { ExitApp(); };

            menu.Items.Add(open);
            menu.Items.Add(openManual);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(restart);
            menu.Items.Add(openLog);
            menu.Items.Add(openDir);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(exit);

            tray = new NotifyIcon();
            tray.ContextMenuStrip = menu;
            tray.Icon = iconOrange;
            SetTooltip(Program.AppName + ": Starting...");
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
                SetState(ServerState.Error, Program.AppName + ": Error (missing files)");
            }
        }

        // ---------------------------------------------------------------- icon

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
                        // microphone capsule
                        using (GraphicsPath cap = new GraphicsPath())
                        {
                            cap.AddArc(11, 5, 10, 10, 180, 180);
                            cap.AddLine(21, 10, 21, 15);
                            cap.AddArc(11, 11, 10, 10, 0, 180);
                            cap.CloseFigure();
                            g.FillPath(white, cap);
                        }
                        // U-mount, stand and base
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

        // ---------------------------------------------------------------- state

        private void SetTooltip(string tooltip)
        {
            if (disposed || tray == null) return;
            if (tooltip == null) tooltip = Program.AppName;
            if (tooltip.Length > 63) tooltip = tooltip.Substring(0, 63);
            tray.Text = tooltip;
        }

        private void SetState(ServerState s, string tooltip)
        {
            if (disposed) return;
            state = s;
            tray.Icon = s == ServerState.Ready ? iconGreen : (s == ServerState.Error ? iconRed : iconOrange);
            SetTooltip(tooltip);
        }

        private bool CheckFiles()
        {
            List<string> missing = new List<string>();
            if (!File.Exists(pythonExe)) missing.Add(".venv\\Scripts\\python.exe");
            if (!File.Exists(appPy)) missing.Add("app.py");
            if (missing.Count == 0) return true;
            MessageBox.Show(
                "Unable to start " + Program.AppName + ": missing files in folder\n" + baseDir + "\n\n- " +
                string.Join("\n- ", missing.ToArray()) +
                "\n\nCreate the virtual environment (py -3.13 -m venv .venv) and install dependencies as described in README.md.",
                Program.AppName + " - Missing files", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return false;
        }

        // ---------------------------------------------------------------- HTTP / Ollama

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
                {
                    Stream stream = resp.GetResponseStream();
                    if (stream == null) return null;
                    using (StreamReader r = new StreamReader(stream, Encoding.UTF8))
                        return r.ReadToEnd();
                }
            }
            catch (Exception)
            {
                return null;
            }
        }

        private static bool HasJsonStatus(string body, string status)
        {
            if (string.IsNullOrEmpty(body)) return false;
            return body.IndexOf("\"status\":\"" + status + "\"", StringComparison.Ordinal) >= 0 ||
                   body.IndexOf("\"status\": \"" + status + "\"", StringComparison.Ordinal) >= 0;
        }

        private static void EnsureOllama()
        {
            try
            {
                if (HttpOk("http://127.0.0.1:11434", 1500)) return;
                string exe = FindOllama();
                if (exe == null) return;
                ProcessStartInfo psi = new ProcessStartInfo(exe, "serve");
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                using (Process.Start(psi))
                {
                    // Ollama runs as an independent background service; dispose only the local Process handle.
                }
            }
            catch (Exception)
            {
                // Ollama is optional: transcription and Verbatim style work without it.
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

        private static bool IsEndpointListening(IPAddress address, int port)
        {
            using (TcpClient c = new TcpClient(address.AddressFamily))
            {
                try
                {
                    IAsyncResult ar = c.BeginConnect(address, port, null, null);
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

        private static bool PortInUse()
        {
            if (IsEndpointListening(IPAddress.Loopback, Program.Port)) return true;
            if (Socket.OSSupportsIPv6 && IsEndpointListening(IPAddress.IPv6Loopback, Program.Port)) return true;
            return false;
        }

        private void StartServer()
        {
            timer.Stop();
            errorShown = false;
            timeoutNotified = false;
            readyTickCount = 0;
            stopping = false;
            SetState(ServerState.Starting, Program.AppName + ": Starting...");

            if (PortInUse())
            {
                string detail = "Port " + Program.Port + " is already in use by another process.\n" +
                    "Close the other program (or an existing Pensieve server) and select \"Restart server\".";
                SetState(ServerState.Error, Program.AppName + ": Error (port in use)");
                ShowError(detail);
                return;
            }

            Process p = null;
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

                p = new Process();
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
                if (p != null && server == null)
                {
                    try { if (!p.HasExited) p.Kill(); } catch (Exception) { }
                    try { p.Dispose(); } catch (Exception) { }
                }
                SetState(ServerState.Error, Program.AppName + ": Error");
                ShowError("Unable to start app.py: " + ex.Message);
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
            if (p == null || stopping || disposed) return;

            bool exited;
            try { exited = p.HasExited; } catch (Exception) { exited = true; }
            if (exited)
            {
                timer.Stop();
                int code = 0;
                try { code = p.ExitCode; } catch (Exception) { }
                SetState(ServerState.Error, Program.AppName + ": Error");
                ShowError("The Pensieve server (app.py) exited unexpectedly (exit code " + code + ").");
                return;
            }

            if (state == ServerState.Ready)
            {
                readyTickCount++;
                if (readyTickCount >= ReadyHealthIntervalTicks)
                {
                    readyTickCount = 0;
                    CheckHealthAsync();
                }
                return;
            }

            if (state == ServerState.Starting)
            {
                if (!timeoutNotified && (DateTime.UtcNow - startedAt).TotalSeconds > StartupTimeoutSeconds)
                {
                    timeoutNotified = true;
                    tray.ShowBalloonTip(5000, Program.AppName,
                        "Model loading is taking more than " + StartupTimeoutSeconds +
                        " seconds. The server is still starting; check the log if it does not finish.",
                        ToolTipIcon.Warning);
                }
                CheckHealthAsync();
            }
        }

        private void CheckHealthAsync()
        {
            if (healthBusy || stopping || disposed) return;
            healthBusy = true;
            Process target = server;
            ThreadPool.QueueUserWorkItem(delegate
            {
                string body = null;
                try
                {
                    body = HttpGet("http://127.0.0.1:" + Program.Port + "/health", 2000);
                }
                catch (Exception)
                {
                    body = null;
                }

                bool ok = HasJsonStatus(body, "ok");
                bool loading = !ok && HasJsonStatus(body, "loading");

                try
                {
                    ui.Post(delegate
                    {
                        healthBusy = false;
                        if (disposed || stopping || target != server) return;

                        if (ok)
                        {
                            if (state != ServerState.Ready)
                            {
                                readyTickCount = 0;
                                SetState(ServerState.Ready, Program.AppName + ": Ready on :" + Program.Port);
                                if (!browserOpened)
                                {
                                    browserOpened = true;
                                    Program.OpenBrowser();
                                }
                            }
                        }
                        else if (loading)
                        {
                            if (state == ServerState.Ready)
                            {
                                startedAt = DateTime.UtcNow;
                                timeoutNotified = false;
                            }
                            SetState(ServerState.Starting, Program.AppName + ": Loading model...");
                        }
                        else if (state == ServerState.Ready)
                        {
                            startedAt = DateTime.UtcNow;
                            timeoutNotified = false;
                            SetState(ServerState.Starting, Program.AppName + ": Reconnecting...");
                        }
                    }, null);
                }
                catch (Exception)
                {
                    healthBusy = false;
                }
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
                    return q.Count == 0 ? "(log is empty)" : string.Join("\n", q.ToArray());
                }
            }
            catch (Exception)
            {
                return "(log unavailable)";
            }
        }

        private void ShowError(string message)
        {
            if (errorShown || disposed) return;
            errorShown = true;
            MessageBox.Show(message + "\n\nLast lines of whisper_server.log:\n\n" + LastLogLines(15),
                Program.AppName + " - Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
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
                    {
                        if (k != null) k.WaitForExit(10000);
                    }
                    if (!p.WaitForExit(10000))
                    {
                        try { p.Kill(); } catch (Exception) { }
                    }
                }
            }
            catch (Exception) { }
            try { p.CancelOutputRead(); p.CancelErrorRead(); } catch (Exception) { }
            try { p.Dispose(); } catch (Exception) { }

            // wait for port release
            for (int i = 0; i < 20 && PortInUse(); i++) Thread.Sleep(250);

            lock (logLock)
            {
                if (logWriter != null) { logWriter.Dispose(); logWriter = null; }
            }
        }

        private void RestartServer()
        {
            if (stopping || exiting || disposed) return;
            if (!CheckFiles())
            {
                SetState(ServerState.Error, Program.AppName + ": Error (missing files)");
                return;
            }
            stopping = true;
            timer.Stop();
            SetState(ServerState.Starting, Program.AppName + ": Restarting...");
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
                MessageBox.Show("whisper_server.log does not exist yet.", Program.AppName,
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                Process.Start(new ProcessStartInfo("notepad.exe", "\"" + logPath + "\"") { UseShellExecute = false });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Unable to open log: " + ex.Message, Program.AppName,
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
                MessageBox.Show("Unable to open folder: " + ex.Message, Program.AppName,
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void ExitApp()
        {
            if (exiting || disposed) return;
            exiting = true;
            stopping = true;
            timer.Stop();
            SetTooltip(Program.AppName + ": Stopping...");
            KillServerTree();
            tray.Visible = false;
            ExitThread();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && !disposed)
            {
                disposed = true;
                stopping = true;
                timer.Stop();
                KillServerTree();
                tray.Visible = false;
                tray.Dispose();
                menu.Dispose();
                boldMenuFont.Dispose();
                timer.Dispose();
                iconGreen.Dispose();
                iconOrange.Dispose();
                iconRed.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
