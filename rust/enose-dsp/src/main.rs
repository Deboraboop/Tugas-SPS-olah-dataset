use std::env;
use enose_dsp::{estimate_tau, moving_average, median_filter};

fn print_f64_list(values: &[f64]) {
    let text = values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    println!("{text}");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        println!("usage: tau fs value1 ... | moving-average width value1 ... | median width value1 ...");
        return;
    }
    match args[0].as_str() {
        "tau" => {
            if args.len() < 3 { println!("NAN"); return; }
            let fs: f64 = args[1].parse().unwrap_or(1.0);
            let values: Vec<f64> = args[2..].iter().map(|v| v.parse().unwrap_or(0.0)).collect();
            println!("{}", estimate_tau(&values, fs));
        }
        "moving-average" => {
            if args.len() < 3 { println!(""); return; }
            let width: usize = args[1].parse().unwrap_or(1);
            let values: Vec<f64> = args[2..].iter().map(|v| v.parse().unwrap_or(0.0)).collect();
            print_f64_list(&moving_average(&values, width));
        }
        "median" => {
            if args.len() < 3 { println!(""); return; }
            let width: usize = args[1].parse().unwrap_or(1);
            let values: Vec<f64> = args[2..].iter().map(|v| v.parse().unwrap_or(0.0)).collect();
            print_f64_list(&median_filter(&values, width));
        }
        _ => println!("unknown-command"),
    }
}
