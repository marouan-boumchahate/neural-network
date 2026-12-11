mod matrix;
mod model;
mod input;
mod operations;

use matrix::Matrix;
use matrix::Type;
use matrix::Function;

use operations::relu_derivative;
use operations::relu;

use model::LayerArch;
use model::build;
use model::forward;
use model::backward;
use model::loss;

fn main() {
    println!(" ------------------------------------------------------");
    println!("| Bismillah, Welcome to Neural Network From Scratch :) |");
    println!(" ------------------------------------------------------\n");    

    let learning_rate: f32 = 3.281;

    let mut input_data = input::row();
    let output: Vec<f32> = vec![input_data.pop().unwrap()];

    // Define the Architecture
    let mut layers_arch: Vec<LayerArch> = Vec::new();
    layers_arch.push(LayerArch { r#type: Type::INPUT, size: 20, activation: Function::NONE });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 32, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 8, activation: Function::RELU });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 16, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::OUTPUT, size: 1, activation: Function::SIGMOID });

    let mut model: Vec<Matrix> = build(&mut layers_arch).unwrap_or(Vec::new());

    forward(&mut model, input_data);
    loss(&model, &output);
    backward(&mut model, &output, &learning_rate);

    println!();
}

