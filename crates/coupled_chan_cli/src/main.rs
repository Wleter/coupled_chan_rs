use coupled_chan_cli::CoupledChanCli;

fn main() -> anyhow::Result<()> {
    CoupledChanCli::parse().execute(coupled_chan_cli::available_problems())
}
