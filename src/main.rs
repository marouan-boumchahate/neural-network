mod matrix;
mod input;
mod activation;

fn main() {
    println!(" ------------------------------------------------------");
    println!("| Bismillah, Welcome to Neural Network From Scratch :) |");
    println!(" ------------------------------------------------------\n");    

    let mut input_data: Vec<Vec<f32>> = matrix::to_column(&input::row());
    let output_data: Vec<Vec<f32>> = vec![input_data.pop().unwrap_or_default()];

    matrix::display(&input_data, "Data Input");
    matrix::display(&output_data, "Data Output");

    let in_l1_weights: Vec<Vec<f32>> = matrix::random(3, input_data.len());
    let mut hidden_layer_1: Vec<Vec<f32>> = matrix::mul(&in_l1_weights, &input_data);
    activation::sigmoid(&mut hidden_layer_1);

    matrix::display(&hidden_layer_1, "Hidden Layer 1");

    let l1_l2_weights: Vec<Vec<f32>> = matrix::random(6, hidden_layer_1.len());
    let mut hidden_layer_2: Vec<Vec<f32>> = matrix::mul(&l1_l2_weights, &hidden_layer_1);
    activation::sigmoid(&mut hidden_layer_2);

    matrix::display(&hidden_layer_2, "Hidden Layer 2");

    let l2_out_weights: Vec<Vec<f32>> = matrix::random(1, hidden_layer_2.len());
    let mut output: Vec<Vec<f32>> = matrix::mul(&l2_out_weights, &hidden_layer_2);
    activation::sigmoid(&mut output);    

    matrix::display(&output, "Model Output");

    println!();
}
