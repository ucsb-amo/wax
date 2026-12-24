"""
waxx.util.notifications
=======================
Lightweight email notification helpers shared across waxx and kexp.

Credentials are read from a two-line plain-text file on the shared Google Drive
(configured via ``waxx.config.ip.EMAIL_CREDENTIALS_FILEPATH``):

    line 1 – sender Gmail address
    line 2 – Gmail app password

This keeps secrets out of any public repository.
"""

import os
import smtplib
import logging
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from waxx.config.ip import EMAIL_CREDENTIALS_FILEPATH

logger = logging.getLogger(__name__)

_SMTP_SERVER = "smtp.gmail.com"
_SMTP_PORT = 587
_SMTP_TIMEOUT_S = 10.
_EXIT_WAIT_S = 20.      # longest the run-done mail may delay process exit


def _load_credentials(credentials_filepath=None):
    """Read (sender_email, app_password) from a two-line text file."""
    path = credentials_filepath or EMAIL_CREDENTIALS_FILEPATH
    # Use utf-8-sig so files written with a UTF-8 BOM (common on Windows)
    # do not leak BOM bytes into the email address/password.
    with open(path, 'r', encoding='utf-8-sig') as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    if len(lines) < 2:
        raise ValueError(
            f"Credential file must contain at least two non-empty lines "
            f"(sender email, app password): {path}"
        )
    return lines[0], lines[1]


def send_email(recipient, subject, body, credentials_filepath=None):
    """Send a plain-text email via Gmail SMTP.

    Parameters
    ----------
    recipient : str
        Destination email address.
    subject : str
        Email subject line.
    body : str
        Plain-text message body.
    credentials_filepath : str, optional
        Path to credential file.  Defaults to
        ``waxx.config.ip.EMAIL_CREDENTIALS_FILEPATH``.
    """
    sender_email, sender_password = _load_credentials(credentials_filepath)

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = recipient
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    # Without a timeout a stalled connection blocks the end of the run forever.
    server = smtplib.SMTP(_SMTP_SERVER, _SMTP_PORT, timeout=_SMTP_TIMEOUT_S)
    server.starttls()
    server.login(sender_email, sender_password)
    server.sendmail(sender_email, recipient, msg.as_string())
    server.quit()


def send_run_done_email(
    run_id,
    experiment_filename,
    timestamp=None,
    recipient='herberthearsall@gmail.com',
    credentials_filepath=None,
):
    """Send a run-completion notification email.

    Subject format: ``run {run_id} done: {experiment basename} - {timestamp}``

    Blocking. Experiments do not call this themselves: ``Expt.end_wax`` sends it
    through :func:`send_run_done_email_async` when ``notify=True``. Failures are
    caught and logged as warnings so they never abort a run.

    Parameters
    ----------
    run_id : int
        The run ID (``self.run_info.run_id`` inside an experiment).
    experiment_filename : str
        Absolute path to the experiment script (pass ``os.path.abspath(__file__)``).
    timestamp : str, optional
        Timestamp string for the subject.  Defaults to the current local time
        formatted as ``YYYY-MM-DD HH:MM:SS``.
    recipient : str, optional
        Destination address.  Defaults to ``herberthearsall@gmail.com``.
    credentials_filepath : str, optional
        Override the default credential file path.
    """
    if timestamp is None:
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    basename = os.path.basename(experiment_filename)
    subject = f"run {run_id} done: {basename} - {timestamp}"
    try:
        send_email(recipient, subject, subject, credentials_filepath)
        logger.info("Run-done notification sent to %s: %s", recipient, subject)
    except Exception as exc:
        logger.warning("Failed to send run-done notification: %s", exc)


_MAIL_LOG_MAX_BYTES = 256 * 1024     # then it starts over; one .old is kept


def send_run_done_email_detached(run_id, experiment_filename):
    """The run-done mail from a small process of its own, so the experiment's
    process does not stay ~1 s longer (and the next run wait) for Gmail. The
    helper touches nothing but the credentials file and the mail server; its
    warnings go to ~/.waxx/logs/run_done_mail.log. If it cannot be started,
    the mail goes from this process, as send_run_done_email_async."""
    import json
    import subprocess
    import sys
    try:
        job = json.dumps({"run_id": int(run_id), "experiment_filename": str(experiment_filename),
                          "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
        folder = os.path.join(os.path.expanduser("~"), ".waxx", "logs")
        os.makedirs(folder, exist_ok=True)
        flags = 0
        if os.name == "nt":
            flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                     | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        path = os.path.join(folder, "run_done_mail.log")
        try:
            if os.path.getsize(path) > _MAIL_LOG_MAX_BYTES:
                os.replace(path, path + ".old")
        except OSError:
            pass                    # no log yet, or another helper still has it open
        with open(path, "ab") as log:
            # only these three handles are inherited: the run's own output pipe
            # is not kept open. cwd: "-m" imports from the current folder first,
            # and a run's folder may hold an email.py of its own
            proc = subprocess.Popen([sys.executable, "-m", "waxx.util.notifications"],
                                    stdin=subprocess.PIPE, stdout=log, stderr=log,
                                    creationflags=flags, close_fds=True, cwd=folder)
        proc.stdin.write(job.encode("utf-8"))
        proc.stdin.close()
        proc.returncode = 0         # not waited for: no ResourceWarning at exit
        return proc
    except Exception as exc:
        logger.warning("run-done mail helper not started (%s); sending from this process", exc)
        return send_run_done_email_async(run_id, experiment_filename)


def _mail_helper():
    """The helper process: one mail, described on stdin; gone after a minute at most."""
    import json
    import sys
    import threading
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    t = threading.Thread(target=send_run_done_email, kwargs=job, daemon=True)
    t.start()
    t.join(60.)
    if t.is_alive():
        logger.warning("run-done mail for run %s given up after 60 s", job.get("run_id"))
    logging.shutdown()
    os._exit(0)                     # a thread stuck on the shared drive cannot hold it


def send_run_done_email_async(run_id, experiment_filename, **kwargs):
    """send_run_done_email on a background thread; returns the Thread.

    The Gmail round trip (credentials off the shared drive, DNS, TLS, login,
    send) takes seconds and nothing at the end of a run depends on it. The
    subject timestamp is fixed here, at call time, not when the send happens.

    The process usually ends right after end(), so the mail needs a chance to
    finish -- but must never be able to hang the exit. The SMTP calls are bounded
    (_SMTP_TIMEOUT_S each); reading the credentials off the shared drive is not.
    So this is a daemon thread, joined at interpreter exit for at most
    _EXIT_WAIT_S: a stuck drive costs that long, once, and loses the mail.
    """
    import atexit
    import threading
    kwargs.setdefault('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    thread = threading.Thread(
        target=send_run_done_email,
        args=(run_id, experiment_filename),
        kwargs=kwargs,
        name="run-done-email",
        daemon=True,
    )
    thread.start()
    atexit.register(thread.join, _EXIT_WAIT_S)
    return thread


if __name__ == "__main__":
    _mail_helper()
