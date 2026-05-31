#include "cnn.h"
#include <iostream>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

using namespace std;

double Sigmoid(double x0)
{
	return 1. / (1.+exp(-x0));
}

double DiffSigmoid(double x0)
{
	double fx0 = Sigmoid(x0);
	return fx0 * (1.-fx0);
}

double ReLU(double x0)
{
	double y = 0.;
	if(x0 > 0.) y = x0;
	return y;
}

double DiffReLU(double x0)
{
	double y = 0.;
	if(x0 > 0.) y = 1.;
	return y;
}

double LeakyReLU(double x0)
{
	double gamma = 0.01;
	double y;
	if(x0 > 0.) y = x0;
	else y = gamma * x0;
	return y;
}

double DiffLeakyReLU(double x0)
{
	double gamma = 0.01;
	double y = gamma;
	if(x0 > 0.) y = 1.;
	return y;
}

Neuron::Neuron(double biase, double learn_rate, ActivationFunction AF)
{
	n_in = n_out = 0;
	v = x = delta = 0.0;
	b = biase;
	rate = learn_rate;
	in.clear();
	out.clear();
	w_in.clear();
	w_out.clear();
	f = df = NULL;
	switch(AF) {
		case SIGMOID:
			f = &Sigmoid;
			df = &DiffSigmoid;
			break;
		case RELU:
			f = &ReLU;
			df = &DiffReLU;
			break;
		case LEAKYRELU:
			f = &LeakyReLU;
			df = &DiffLeakyReLU;
			break;
		default:
			break;
	}
}

void Neuron::forward()
{
	v = b;
	for(int i=0; i<n_in; i++) v += in[i]->x * w_in[i];
	x = f(v);
}

void Neuron::backward()
{
	delta = 0.;
	for(int i=0; i<n_out; i++) delta += out[i]->delta * (*w_out[i]);
	delta *= df(v);
}

void Neuron::backward(double expect)
{
	delta = (expect - x) * df(v);
}

void Neuron::update()
{
	for(int i=0; i<n_in; i++) {
		w_in[i] += rate * delta * in[i]->x;
		if(isnan(w_in[i])) abort();
	}
	b += rate * delta;
	if(isnan(b)) abort();
}

void Layer::copy_x(vector<double> xarray)
{
	if(xarray.size() != (unsigned int)n_neuron) {
		cout << "Error: The length of x-array is not coincident." << endl;
		abort();
	}
	for(unsigned int i=0;i<xarray.size();i++) neurons[i].x = xarray[i];
}

void Layer::forward()
{
	for(int i=0; i<n_neuron; i++) neurons[i].forward();
}

void Layer::backward()
{
	for(int i=0; i<n_neuron; i++) neurons[i].backward();
}

void Layer::calc_delta(vector<double> output)
{
	for(int i=0; i<n_neuron; i++) neurons[i].backward(output[i]);
}

void Layer::update()
{
	for(int i=0; i<n_neuron; i++) neurons[i].update();
}

void NeutralNetwork::load_data()
{
	ifstream test("Test.dat");
	vector<double> all_x, all_y;
	double tx, ty;
	while(test >> tx >> ty) {
		all_x.push_back(tx);
		all_y.push_back(ty);
	}
	test.close();

	if(all_x.empty()) {
		cout << "Error: No training data found." << endl;
		abort();
	}

	x_min = x_max = all_x[0];
	y_min = y_max = all_y[0];
	for(size_t i = 1; i < all_x.size(); i++) {
		if(all_x[i] < x_min) x_min = all_x[i];
		if(all_x[i] > x_max) x_max = all_x[i];
		if(all_y[i] < y_min) y_min = all_y[i];
		if(all_y[i] > y_max) y_max = all_y[i];
	}

	double x_range = x_max - x_min;
	double y_range = y_max - y_min;
	for(size_t i = 0; i < all_x.size(); i++) {
		vector<double> nx(1, (all_x[i] - x_min) / x_range);
		vector<double> ny(1, (all_y[i] - y_min) / y_range);
		train_data.push_back(make_pair(nx, ny));
	}

	cout << "Loaded " << train_data.size() << " samples." << endl;
	cout << "x: [" << x_min << ", " << x_max << "], y: [" << y_min << ", " << y_max << "]" << endl;
}

NeutralNetwork::NeutralNetwork()
{
	vector<double> data;
	double d;
	string line;
	ifstream cfg("param.cfg");
	while(getline(cfg, line)) {
		if(line.empty() || line[0] == '#') continue;
		istringstream iss(line);
		while(iss >> d) data.push_back(d);
	}
	cfg.close();

	n_layer = round(data[0]);
	layers.resize(n_layer);
	double learn_rate = data[n_layer+1];
	err_limit = data[n_layer+2];
	ActivationFunction AF = (ActivationFunction)round(data[n_layer+3]);
	double biase = data[n_layer+4];
	epoch = round(data[n_layer+5]);
	rng.seed(random_device()());

	Neuron init(biase, learn_rate, AF);
	for(int i=0; i<n_layer; i++) {
		layers[i].n_neuron = round(data[i+1]);
		layers[i].neurons.reserve(layers[i].n_neuron);
		for(int j=0;j<layers[i].n_neuron;j++) layers[i].neurons.push_back(init);
	}
	for(int i=0;i<n_layer-1;i++) {
		connect(i,i+1,FULL);
	}

	load_data();
}

void NeutralNetwork::connect(int left, int right, ConnectionMethod method)
{
	// He initialization for ReLU-based activations: sqrt(6/n_in)
	int w_tmp = sqrt(6.0 / layers[left].n_neuron) * RAND_MAX;
	layers[left].out.push_back(&layers[right]);
	layers[right].in.push_back(&layers[left]);
	if(method == FULL) {
		for(int i=0;i<layers[right].n_neuron;i++) layers[right].neurons[i].w_in.reserve(layers[left].n_neuron);
		for(int i=0;i<layers[left].n_neuron;i++) layers[left].neurons[i].w_out.reserve(layers[right].n_neuron);
		for(int i=0;i<layers[right].n_neuron;i++) {
			for(int j=0;j<layers[left].n_neuron;j++) {
				layers[right].neurons[i].in.push_back(&(layers[left].neurons[j]));
				layers[right].neurons[i].w_in.push_back((-w_tmp+rand()%(2*w_tmp))/(double)RAND_MAX);
				layers[right].neurons[i].n_in++;
				layers[left].neurons[j].out.push_back(&(layers[right].neurons[i]));
				layers[left].neurons[j].w_out.push_back(&(layers[right].neurons[i].w_in.back()));
				layers[left].neurons[j].n_out++;
			}
		}
	}
}

void NeutralNetwork::forward(vector<double> x)
{
	layers.front().copy_x(x);
	for(int i=1;i<n_layer;i++) layers[i].forward();
}

void NeutralNetwork::backward(vector<double> y)
{
	layers.back().calc_delta(y);
	for(int i=n_layer-2;i>0;i--) layers[i].backward();
	for(int i=n_layer-1;i>0;i--) layers[i].update();
}

double NeutralNetwork::get_error(vector<double> expect)
{
	double err = 0.;
	for(unsigned int i=0; i<layers.back().neurons.size(); i++)
		err += (expect[i]-layers.back().neurons[i].x)*(expect[i]-layers.back().neurons[i].x);
	err = sqrt(err);
	return err;
}

void NeutralNetwork::show_network()
{
	cout<<"\n----------Network Information----------\n"<<endl;
	for(int i=1;i<n_layer;i++) {
		cout << "\n--- Layer " << i+1 << " ---\n" << endl;
		for(int j=0;j<layers[i].n_neuron;j++) {
			cout << "Neuron " << j+1 << ":" << endl;
			cout << "    w = [";
			for(int k=0;k<layers[i].neurons[j].n_in;k++) cout << layers[i].neurons[j].w_in[k] << " ";
			cout << '\b' << "]" << endl;
			cout << "    b = " << layers[i].neurons[j].b << endl;
		}
	}
	cout<<"\n----------Network Information----------\n"<<endl;
}

void NeutralNetwork::train()
{
	for(int m = 0; m < epoch; m++) {
		shuffle(train_data.begin(), train_data.end(), rng);
		double total_err = 0.0;
		for(size_t s = 0; s < train_data.size(); s++) {
			forward(train_data[s].first);
			backward(train_data[s].second);
			total_err += get_error(train_data[s].second);
		}
		double avg_err = total_err / train_data.size();
		double avg_err_real = avg_err * (y_max - y_min);
		cout << "\rEpoch " << m+1 << "/" << epoch
		     << "  avg_err(norm)=" << avg_err
		     << "  avg_err(real)=" << avg_err_real << "    ";
		if(avg_err < err_limit) {
			cout << "\nReached error limit, stopping early." << endl;
			break;
		}
	}
	cout << "\nFinish training!" << endl;
}

void NeutralNetwork::validate()
{
	cout << "Validation:" << endl;
	double x_range = x_max - x_min;
	double y_range = y_max - y_min;
	vector<double> input;
	double tmp;
	for(unsigned int i=0; i<layers.front().neurons.size(); i++) {
		cin >> tmp;
		input.push_back((tmp - x_min) / x_range);
	}
	forward(input);
	for(unsigned int i=0; i<layers.back().neurons.size(); i++) {
		double pred_real = layers.back().neurons[i].x * y_range + y_min;
		cout << pred_real << " ";
	}
	cout << endl;
}

void NeutralNetwork::validate_original_x()
{
	double x_range = x_max - x_min;
	double y_range = y_max - y_min;

	ifstream test("Test.dat");
	ofstream validate("Validate.dat");
	double tx, ty;
	while(test >> tx >> ty) {
		vector<double> nx(1, (tx - x_min) / x_range);
		forward(nx);
		double pred_real = layers.back().neurons[0].x * y_range + y_min;
		validate << tx << "\t" << pred_real << "\n";
	}
	test.close();
	validate.close();
	cout << "Validation results written to Validate.dat" << endl;
}
