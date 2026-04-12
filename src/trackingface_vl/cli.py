import typer

from trackingface_vl.doctor import build_doctor_report

app = typer.Typer(no_args_is_help=True)


@app.callback()
def app_callback() -> None:
    """TrackingFace-VL command group."""


@app.command("doctor")
def doctor_command() -> None:
    for line in build_doctor_report():
        typer.echo(line)
