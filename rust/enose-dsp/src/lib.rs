pub fn moving_average(x: &[f64], width: usize) -> Vec<f64> {
    if x.is_empty() { return vec![]; }
    let width = width.max(1);
    let radius = (width - 1) / 2;
    x.iter().enumerate().map(|(i, _)| {
        let k = i as isize + radius as isize;
        let mut sum = 0.0;
        for j in 0..x.len() as isize {
            let h_index = k - j;
            if h_index >= 0 && h_index < width as isize {
                sum += x[j as usize] / width as f64;
            }
        }
        sum
    }).collect()
}

pub fn median_filter(x: &[f64], width: usize) -> Vec<f64> {
    if x.is_empty() { return vec![]; }
    let mut width = width.max(1);
    if width % 2 == 0 { width += 1; }
    let radius = width / 2;
    x.iter().enumerate().map(|(i, _)| {
        let mut window = Vec::with_capacity(width);
        for offset in -(radius as isize)..=(radius as isize) {
            let index = (i as isize + offset).clamp(0, (x.len()-1) as isize) as usize;
            window.push(x[index]);
        }
        window.sort_by(|a,b| a.partial_cmp(b).unwrap());
        window[window.len()/2]
    }).collect()
}

pub fn estimate_tau(x: &[f64], fs: f64) -> f64 {
    if x.is_empty() { return f64::NAN; }
    let count = (x.len()/10).max(1);
    let mut baseline_values = x[..count].to_vec();
    baseline_values.sort_by(|a,b| a.partial_cmp(b).unwrap());
    let baseline = baseline_values[baseline_values.len()/2];
    let peak = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let target = baseline + 0.632*(peak-baseline);
    for (i, value) in x.iter().enumerate() {
        if *value >= target { return i as f64 / fs; }
    }
    f64::NAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_average_known_output() {
        let out = moving_average(&[1.0,2.0,3.0,4.0], 3);
        assert!((out[0]-1.0).abs() < 1e-12);
        assert!((out[3]-7.0/3.0).abs() < 1e-12);
    }

    #[test]
    fn median_known_output() {
        let out = median_filter(&[1.0,100.0,3.0], 3);
        assert_eq!(out, vec![1.0,3.0,3.0]);
    }

    #[test]
    fn tau_known_output() {
        assert!((estimate_tau(&[0.0,0.0,1.0,1.0],10.0)-0.2).abs() < 1e-12);
    }
}
