use coupled_chan_cli::{
    CoupledChanCli,
    available_problems,
};

fn main() -> anyhow::Result<()> {
    CoupledChanCli::parse().execute(available_problems())
}
