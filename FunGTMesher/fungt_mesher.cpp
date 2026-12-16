#include "fungt_mesher.hpp"
#include "Mesh/obj_exporter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string expand_environment_variable(const std::string &value) {
  if (value.size() < 4 || value.substr(0, 2) != "${" || value.back() != '}') {
    return value;
  }

  const std::string variable_name = value.substr(2, value.size() - 3);
  const char *variable_value = std::getenv(variable_name.c_str());
  if (variable_value == nullptr || variable_value[0] == '\0') {
    throw std::runtime_error("Environment variable is not set: " +
                             variable_name);
  }

  return variable_value;
}

flib::ftensor upload_tensor(const std::vector<std::size_t> &shape,
                            const std::vector<float> &values,
                            sycl::queue &queue) {
  flib::ftensor tensor(shape, queue);
  tensor.copy_from(values.data(), queue).wait();
  return tensor;
}

} // namespace

FunGTMesher::FunGTMesher() {

  m_image_tokenizer = std::make_shared<fgtm_tools::ImageTokenizer>();
  m_image_encoder = std::make_shared<fgtm_tools::ImageEncoder>();
  m_triplane_decoder = std::make_shared<fgtm_tools::TriplaneDecoder>();
  m_nerf = std::make_shared<fgtm_tools::NeRF>();

  switch (ComputeBackend::GetBackend()) {
  case Backend::SYCL_CUDA:
    m_backend_name = "cuda";
    m_vendor = flib::vendor::NVIDIA;
    m_backend = flib::backend::CUDA;
    break;
  case Backend::SYCL_LEVEL_ZERO:
    m_backend_name = "level_zero";
    m_vendor = flib::vendor::INTEL;
    m_backend = flib::backend::LEVEL_ZERO;
    break;
  case Backend::SYCL_OPENCL:
    m_backend_name = "opencl";
    m_vendor = flib::vendor::INTEL;
    m_backend = flib::backend::OPENCL;
    break;
  default:
    break;
  }

  flib::sycl_handler::register_queue(m_backend_name, flib::device::GPU,
                                     m_vendor, m_backend, true);
  m_queue = flib::sycl_handler::get_queue(m_backend_name);
  flib::sycl_handler::get_device_info(m_backend_name);
  // Enable joint-matrix dispatch.
  flib::sycl_handler::enable_joint_matrix(m_backend_name);
}

void FunGTMesher::generate(const std::string &path_image,
                           const std::string &path_output,
                           ImageResolution resolution) {
  if (!m_model_set) {
    throw std::runtime_error(
        "FunGTMesher::set_model() must be called before generate()");
  }

  const std::filesystem::path output_path(path_output);
  const std::filesystem::path diagnostic_directory =
      output_path.has_parent_path() ? output_path.parent_path() : ".";

  using Clock = std::chrono::steady_clock;
  const auto total_start = Clock::now();

  const auto tokenizer_start = Clock::now();
  auto image_features = image_tokenizer(path_image, resolution);
  const auto tokenizer_end = Clock::now();
  /*export_image_features(
      image_features,
      (diagnostic_directory / "funlib_after_embeddings.bin").string());*/

  const auto encoder_start = Clock::now();
  image_encoder(image_features, diagnostic_directory.string());
  const auto encoder_end = Clock::now();

  // The 224 path preserves its validated CLS removal. The 512 path keeps all
  // 1025 encoded tokens for cross-attention.
  const auto cls_start = Clock::now();
  auto image_tokens = [&]() {
    if (resolution == ImageResolution::HighResolution512) {
      image_features.reshape({1, 1025, 768});
      return std::move(image_features);
    }
    return drop_cls_token(image_features);
  }();
  const auto cls_end = Clock::now();

  // Convert encoded image tokens into triplane features.
  const auto decoder_start = Clock::now();
  auto triplane_features =
      decode_triplane(image_tokens, diagnostic_directory.string());
  const auto decoder_end = Clock::now();

  // Detokenize and upsample the three feature planes.
  const auto post_process_start = Clock::now();
  auto upsampled_triplane =
      post_process_triplane(std::move(triplane_features));
  const auto post_process_end = Clock::now();
  /*export_image_features(
      upsampled_triplane,
      (diagnostic_directory / "funlib_upsample_output.bin").string());*/

  // Query the triplane on a 64^3 grid and predict one density per point.
  const auto nerf_start = Clock::now();
  auto nerf_weights = load_nerf_weights();
  auto density_grid =
      m_nerf->compute_density(upsampled_triplane, nerf_weights, m_queue);
  const auto nerf_end = Clock::now();

  const flib::graphics::marching_cubes::Settings marching_cubes_settings{
      30.0f,
      {-0.87f, -0.87f, -0.87f},
      {0.87f, 0.87f, 0.87f}};
  const auto marching_cubes_start = Clock::now();
  auto mesh = flib::graphics::marching_cubes::generate_mesh(
      density_grid, marching_cubes_settings, m_queue);
  const auto marching_cubes_end = Clock::now();

  const auto color_start = Clock::now();
  mesh.colors = m_nerf->compute_color(
      upsampled_triplane, mesh.positions, nerf_weights, m_queue);
  const auto color_end = Clock::now();

  fgtm::ObjExporter exporter;
  exporter.export_mesh(mesh, path_output, m_queue);

  const auto total_end = Clock::now();
  const auto milliseconds = [](Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
  };

  std::cout << "Tokenizer: " << milliseconds(tokenizer_start, tokenizer_end)
            << " ms\n";
  std::cout << "Image encoder: " << milliseconds(encoder_start, encoder_end)
            << " ms\n";
  std::cout << "Image-token preparation: "
            << milliseconds(cls_start, cls_end) << " ms\n";
  std::cout << "Triplane decoder: " << milliseconds(decoder_start, decoder_end)
            << " ms\n";
  std::cout << "Triplane post-process: "
            << milliseconds(post_process_start, post_process_end) << " ms\n";
  std::cout << "NeRF density grid: " << milliseconds(nerf_start, nerf_end)
            << " ms\n";
  std::cout << "Marching cubes: "
            << milliseconds(marching_cubes_start, marching_cubes_end)
            << " ms (" << mesh.positions.getShape()[0] / 3
            << " triangles)\n";
  std::cout << "Vertex colors: " << milliseconds(color_start, color_end)
            << " ms\n";
  std::cout << "Total execution: " << milliseconds(total_start, total_end)
            << " ms\n";
}

flib::ftensor FunGTMesher::drop_cls_token(const flib::ftensor &tokens) {
  constexpr std::size_t token_count = 197;
  constexpr std::size_t embedding_size = 768;

  if (tokens.getShape() !=
      std::vector<std::size_t>{token_count, embedding_size}) {
    throw std::invalid_argument(
        "CLS removal expects image tokens with shape [197,768]");
  }

  // Funlib has no tensor slice operation yet, so copy all patch tokens after
  // CLS to the host and upload them as [B, N, D] = [1, 196, 768].
  const auto encoded = tokens.to_host(m_queue);
  std::vector<float> patches(encoded.begin() + embedding_size, encoded.end());
  return upload_tensor({1, token_count - 1, embedding_size}, patches, m_queue);
}

DecoderWeights FunGTMesher::load_decoder_weights() {
  auto weights = m_weight_loader.scope("decoder");
  DecoderWeights decoder;

  // These weights are used once before and after all 16 decoder blocks.
  decoder.norm = upload_tensor({1024}, weights.get("norm.weight"), m_queue);
  decoder.norm_bias = upload_tensor({1024}, weights.get("norm.bias"), m_queue);
  decoder.projection_in =
      upload_tensor({1024, 1024}, weights.get("proj_in.weight"), m_queue);
  decoder.projection_in_bias =
      upload_tensor({1024}, weights.get("proj_in.bias"), m_queue);
  decoder.projection_out =
      upload_tensor({1024, 1024}, weights.get("proj_out.weight"), m_queue);
  decoder.projection_out_bias =
      upload_tensor({1024}, weights.get("proj_out.bias"), m_queue);

  decoder.blocks.reserve(16);
  for (std::size_t block = 0; block < 16; ++block) {
    const std::string prefix = "block." + std::to_string(block) + ".";
    BlockWeights block_weights;

    // Self-attention weights for this block.
    block_weights.norm1 =
        upload_tensor({1024}, weights.get(prefix + "norm1.weight"), m_queue);
    block_weights.norm1_bias =
        upload_tensor({1024}, weights.get(prefix + "norm1.bias"), m_queue);
    block_weights.self_query = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn1.to_q.weight"), m_queue);
    block_weights.self_key = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn1.to_k.weight"), m_queue);
    block_weights.self_value = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn1.to_v.weight"), m_queue);
    block_weights.self_output = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn1.to_out.0.weight"), m_queue);
    block_weights.self_output_bias = upload_tensor(
        {1024}, weights.get(prefix + "attn1.to_out.0.bias"), m_queue);

    // Cross-attention projects image features from 768 to 1024.
    block_weights.norm2 =
        upload_tensor({1024}, weights.get(prefix + "norm2.weight"), m_queue);
    block_weights.norm2_bias =
        upload_tensor({1024}, weights.get(prefix + "norm2.bias"), m_queue);
    block_weights.cross_query = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn2.to_q.weight"), m_queue);
    block_weights.cross_key = upload_tensor(
        {1024, 768}, weights.get(prefix + "attn2.to_k.weight"), m_queue);
    block_weights.cross_value = upload_tensor(
        {1024, 768}, weights.get(prefix + "attn2.to_v.weight"), m_queue);
    block_weights.cross_output = upload_tensor(
        {1024, 1024}, weights.get(prefix + "attn2.to_out.0.weight"), m_queue);
    block_weights.cross_output_bias = upload_tensor(
        {1024}, weights.get(prefix + "attn2.to_out.0.bias"), m_queue);

    // GEGLU expands 1024 to 8192, halves it to 4096, then returns to 1024.
    block_weights.norm3 =
        upload_tensor({1024}, weights.get(prefix + "norm3.weight"), m_queue);
    block_weights.norm3_bias =
        upload_tensor({1024}, weights.get(prefix + "norm3.bias"), m_queue);
    block_weights.geglu = upload_tensor(
        {8192, 1024}, weights.get(prefix + "ff.net.0.proj.weight"), m_queue);
    block_weights.geglu_bias = upload_tensor(
        {8192}, weights.get(prefix + "ff.net.0.proj.bias"), m_queue);
    block_weights.ffn_output = upload_tensor(
        {1024, 4096}, weights.get(prefix + "ff.net.2.weight"), m_queue);
    block_weights.ffn_output_bias =
        upload_tensor({1024}, weights.get(prefix + "ff.net.2.bias"), m_queue);

    decoder.blocks.push_back(std::move(block_weights));
  }

  return decoder;
}

flib::ftensor
FunGTMesher::decode_triplane(const flib::ftensor &image_tokens,
                             const std::string &diagnostic_directory) {
  using Clock = std::chrono::steady_clock;

  // Three learned 32x32 planes, each with 1024 feature channels.
  auto triplane_tokens = upload_tensor(
      {3, 1024, 32, 32}, m_weight_loader.get("tokenizer.embeddings"), m_queue);
  auto decoder_weights = load_decoder_weights();
  m_queue.wait_and_throw();

  const auto inference_start = Clock::now();
  auto decoded = m_triplane_decoder->decode(
      triplane_tokens, image_tokens, decoder_weights, diagnostic_directory,
      m_queue);
  m_queue.wait_and_throw();
  const auto inference_end = Clock::now();

  const auto milliseconds = [](Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
  };
  std::cout << "Decoder inference: "
            << milliseconds(inference_start, inference_end) << " ms\n";

  return decoded;
}

flib::ftensor
FunGTMesher::post_process_triplane(flib::ftensor decoder_output) {
  constexpr std::size_t plane_count = 3;
  constexpr std::size_t input_channels = 1024;
  constexpr std::size_t input_size = 32;
  constexpr std::size_t output_channels = 40;

  if (decoder_output.getShape() !=
      std::vector<std::size_t>{1, input_channels,
                               plane_count * input_size * input_size}) {
    throw std::invalid_argument(
        "Triplane post-process expects shape [1,1024,3072]");
  }

  // Expose the plane and spatial dimensions: [B,Ct,Np*Hp*Wp] ->
  // [B,Ct,Np,Hp,Wp].
  decoder_output.reshape(
      {1, input_channels, plane_count, input_size, input_size});

  // Move planes before channels: [B,Ct,Np,Hp,Wp] -> [B,Np,Ct,Hp,Wp].
  auto triplane = flib::tensor_operations::permute(
      decoder_output, {0, 2, 1, 3, 4}, m_queue);

  // Treat each plane as one NCHW batch element.
  triplane.reshape({plane_count, input_channels, input_size, input_size});

  auto weight = upload_tensor(
      {input_channels, output_channels, 2, 2},
      m_weight_loader.get("post_processor.upsample.weight"), m_queue);
  auto bias =
      upload_tensor({output_channels},
                    m_weight_loader.get("post_processor.upsample.bias"),
                    m_queue);

  // Kernel=2 and stride=2 produce [3,40,64,64] without overlap.
  return flib::operations::convolution2dTranspose(
      triplane, weight, bias, 2, 0, 0, 1, m_queue);
}

fgtm_tools::NeRFWeights FunGTMesher::load_nerf_weights() {
  static constexpr std::size_t layer_indices[] = {0,  2,  4,  6,  8,
                                                   10, 12, 14, 16, 18};

  fgtm_tools::NeRFWeights weights;
  weights.layers.reserve(10);

  for (std::size_t layer = 0; layer < 10; ++layer) {
    const std::size_t manifest_index = layer_indices[layer];
    const std::string prefix =
        "decoder.layers." + std::to_string(manifest_index);
    const std::size_t input_size = layer == 0 ? 120 : 64;
    const std::size_t output_size = layer == 9 ? 4 : 64;

    fgtm_tools::NeRFData data;
    data.weight = upload_tensor(
        {output_size, input_size},
        m_weight_loader.get(prefix + ".weight"), m_queue);
    data.bias = upload_tensor({output_size},
                              m_weight_loader.get(prefix + ".bias"), m_queue);
    weights.layers.push_back(std::move(data));
  }

  return weights;
}

void FunGTMesher::export_density_grid(const flib::ftensor &density,
                                      const std::string &path_output) {
  const auto host_density = density.to_host(m_queue);
  std::ofstream output(path_output, std::ios::binary);
  if (!output.is_open()) {
    throw std::runtime_error("Failed to open density grid output: " +
                             path_output);
  }

  output.write(
      reinterpret_cast<const char *>(host_density.data()),
      static_cast<std::streamsize>(host_density.size() * sizeof(float)));
  if (!output) {
    throw std::runtime_error("Failed to write density grid: " + path_output);
  }
}

void FunGTMesher::rcf() {
  const std::string path = getAssetPath("fungt-mesher.config");
  std::ifstream config(path);
  if (!config.is_open()) {
    throw std::runtime_error("Failed to open configuration file: " + path);
  }

  std::string model_path;
  std::string line;
  while (std::getline(config, line)) {
    const std::size_t separator = line.find('=');
    if (separator == std::string::npos) {
      continue;
    }

    std::string key = line.substr(0, separator);
    std::string value = line.substr(separator + 1);
    const auto trim = [](std::string &text) {
      const std::size_t first = text.find_first_not_of(" \t\r\n");
      if (first == std::string::npos) {
        text.clear();
        return;
      }
      const std::size_t last = text.find_last_not_of(" \t\r\n");
      text = text.substr(first, last - first + 1);
    };
    trim(key);
    trim(value);

    if (key == "model_path") {
      value = expand_environment_variable(value);
      std::filesystem::path resolved_path(value);

      // If provided a relative path in the config file, resolve it against
      // the root folder
      if (resolved_path.is_relative()) {
        resolved_path = findProjectRoot() / resolved_path;
      }

      resolved_path = std::filesystem::weakly_canonical(resolved_path);

      if (!std::filesystem::exists(resolved_path)) {
        throw std::runtime_error("Model weights path does not exist: " +
                                 resolved_path.string());
      }

      model_path = resolved_path.string();
      break;
    }
  }

  if (model_path.empty()) {
    throw std::runtime_error(
        "Configuration file does not define model_path: " + path);
  }

  m_weight_loader.set_model_path(model_path);
  m_model_set = true;
}

flib::ftensor
FunGTMesher::image_tokenizer(const std::string &path_image,
                             ImageResolution resolution) {
  auto weights = m_weight_loader.scope("image_tokenizer");

  const auto &weight_data = weights.get("patch_projection.weight");

  const auto &bias_data = weights.get("patch_projection.bias");

  const auto &cls_token_data = weights.get("cls_token");

  const auto &pos_embed_data = weights.get("position_embeddings");

  flib::ftensor projection_weight({768, 768}, m_queue);
  flib::ftensor projection_bias({768}, m_queue);
  flib::ftensor cls_token({1, 768}, m_queue);
  flib::ftensor position_embeddings({197, 768}, m_queue);

  projection_weight.copy_from(weight_data.data(), m_queue).wait();
  projection_bias.copy_from(bias_data.data(), m_queue).wait();
  cls_token.copy_from(cls_token_data.data(), m_queue).wait();
  position_embeddings.copy_from(pos_embed_data.data(), m_queue).wait();

  auto tokens = resolution == ImageResolution::HighResolution512
                    ? m_image_tokenizer->tokenize512(
                          path_image, projection_weight, projection_bias,
                          cls_token, position_embeddings, m_queue)
                    : m_image_tokenizer->tokenize(
                          path_image, projection_weight, projection_bias,
                          cls_token, position_embeddings, m_queue);

  return tokens;
}

void FunGTMesher::image_encoder(flib::ftensor &tokens,
                                const std::string &diagnostic_directory) {
  for (std::size_t layer = 0; layer < 12; ++layer) {
    auto weights = m_weight_loader.scope("image_tokenizer");
    const std::string layer_prefix =
        "encoder.layer." + std::to_string(layer) + ".";

    fgtm_tools::EncoderLayerWeights device_weights;
    device_weights.norm_before_weight = upload_tensor(
        {768}, weights.get(layer_prefix + "layernorm_before.weight"), m_queue);
    device_weights.norm_before_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "layernorm_before.bias"), m_queue);

    device_weights.query_weight = upload_tensor(
        {768, 768},
        weights.get(layer_prefix + "attention.attention.query.weight"),
        m_queue);
    device_weights.query_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "attention.attention.query.bias"),
        m_queue);
    device_weights.key_weight = upload_tensor(
        {768, 768},
        weights.get(layer_prefix + "attention.attention.key.weight"), m_queue);
    device_weights.key_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "attention.attention.key.bias"),
        m_queue);
    device_weights.value_weight = upload_tensor(
        {768, 768},
        weights.get(layer_prefix + "attention.attention.value.weight"),
        m_queue);
    device_weights.value_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "attention.attention.value.bias"),
        m_queue);

    device_weights.attention_weight = upload_tensor(
        {768, 768}, weights.get(layer_prefix + "attention.output.dense.weight"),
        m_queue);
    device_weights.attention_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "attention.output.dense.bias"),
        m_queue);

    device_weights.norm_after_weight = upload_tensor(
        {768}, weights.get(layer_prefix + "layernorm_after.weight"), m_queue);
    device_weights.norm_after_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "layernorm_after.bias"), m_queue);

    device_weights.ffn_expand_weight = upload_tensor(
        {3072, 768}, weights.get(layer_prefix + "intermediate.dense.weight"),
        m_queue);
    device_weights.ffn_expand_bias = upload_tensor(
        {3072}, weights.get(layer_prefix + "intermediate.dense.bias"), m_queue);
    device_weights.ffn_reduce_weight = upload_tensor(
        {768, 3072}, weights.get(layer_prefix + "output.dense.weight"),
        m_queue);
    device_weights.ffn_reduce_bias = upload_tensor(
        {768}, weights.get(layer_prefix + "output.dense.bias"), m_queue);

    m_image_encoder->set_weights(std::move(device_weights));
    m_image_encoder->encode_layer(tokens, m_queue);

    /*export_image_features(
        tokens, (std::filesystem::path(diagnostic_directory) /
                 ("funlib_after_layer" + std::to_string(layer) + ".bin"))
                    .string());*/
  }

  auto final_norm_weight = upload_tensor(
      {768}, m_weight_loader.get("image_tokenizer.model.layernorm.weight"),
      m_queue);
  auto final_norm_bias = upload_tensor(
      {768}, m_weight_loader.get("image_tokenizer.model.layernorm.bias"),
      m_queue);

  tokens = flib::operations::layer_norm(tokens, final_norm_weight,
                                        final_norm_bias, 1.0e-12f, m_queue);
}
