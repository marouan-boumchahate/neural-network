mod matrix;
mod model;
mod input;
mod operations;

use matrix::Matrix;
use matrix::Type;
use matrix::Function;

//use operations::relu;

use model::LayerArch;
use model::build;
use model::forward;

fn main() {
    println!(" ------------------------------------------------------");
    println!("| Bismillah, Welcome to Neural Network From Scratch :) |");
    println!(" ------------------------------------------------------\n");    

    let mut input_data = input::row();
    let output = input_data.pop();

    // Define the Architecture
    let mut layers_arch: Vec<LayerArch> = Vec::new();
    layers_arch.push(LayerArch { r#type: Type::INPUT, size: 20, activation: Function::NONE });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 32, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 8, activation: Function::RELU });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 16, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::OUTPUT, size: 1, activation: Function::SIGMOID });

    let mut model: Vec<Matrix> = build(&mut layers_arch).unwrap_or(Vec::new());
//    for layer in &model { layer.line(); }
    model[3].display();
    // Forward Pass
    forward(&mut model, input_data);        
    println!("\n");
    model[3].display();
    // Loss

    // Backward Pass

    // Save Model (Weights)

    // Testing
    //let mut result: Vec<f32> = vec![-6.8, 2.9, 1.0];
    //relu(&mut result);

    println!();
}

