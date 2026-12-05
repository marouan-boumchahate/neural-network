mod matrix;
mod input;
mod activation;

use matrix::Matrix;
use matrix::Type;
use matrix::Function;

struct LayerArch {
    r#type: Type,
    size: usize,
    activation: Function
}

fn model_architecture(arch_layers: &mut Vec<LayerArch>) -> Option<Vec<Matrix>> {
    let mut layers: Vec<Matrix> = Vec::new();

    if arch_layers[0].r#type != Type::INPUT || arch_layers[arch_layers.len() - 1].r#type != Type::OUTPUT {
	println!("ERROR (src/main.rs -> model_architecture()): Missing INPUT or OUTPUT layer.");
	return None;
    }

    if arch_layers[0].activation != Function::NONE {
	println!("WARNING (src/main.rs -> model_architecture()): Reseting INPUT layer's activation function to NONE.");
	arch_layers[0].activation = Function::NONE;
    }

    for layer in arch_layers {
	if layer.r#type != Type::INPUT {
	    layers.push(Matrix::new(Type::WEIGHT, Function::NONE, layers[layers.len() - 1].get_row(), layer.size));
	}
	layers.push(Matrix::new(layer.r#type.clone(), layer.activation.clone(), 1, layer.size));
    }

    Some(layers)
}


fn main() {
    println!(" ------------------------------------------------------");
    println!("| Bismillah, Welcome to Neural Network From Scratch :) |");
    println!(" ------------------------------------------------------\n");    

    let mut input_data = input::row();
    let output = input_data.pop();

    let mut layers_arch: Vec<LayerArch> = Vec::new();
    layers_arch.push(LayerArch { r#type: Type::INPUT, size: 20, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 32, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 8, activation: Function::RELU });
    layers_arch.push(LayerArch { r#type: Type::HIDDEN_LAYER, size: 16, activation: Function::SIGMOID });
    layers_arch.push(LayerArch { r#type: Type::OUTPUT, size: 1, activation: Function::SIGMOID });

    let model: Vec<Matrix> = model_architecture(&mut layers_arch).unwrap_or(Vec::new());
    for layer in model { layer.line(); }

    println!();
}
