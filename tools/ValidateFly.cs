using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;

internal static class ValidateFly
{
    private static int Main()
    {
        string root = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        if (string.IsNullOrEmpty(root))
        {
            root = ".";
        }
        string script = Path.Combine(root, "scripts", "validate_fly.py");
        ProcessStartInfo psi = new ProcessStartInfo();
        psi.FileName = "py";
        psi.Arguments = "-3 \"" + script + "\"";
        psi.WorkingDirectory = root;
        psi.UseShellExecute = false;
        try
        {
            Process proc = Process.Start(psi);
            if (proc == null)
            {
                return 1;
            }
            proc.WaitForExit();
            int code = proc.ExitCode;
            proc.Dispose();
            return code;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("ValidateFly needs Python 3 (`py`) on PATH.");
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }
}
