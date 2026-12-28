#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <png.h>

#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define STB_IMAGE_IMPLEMENTATION
#include <../tinygltf/tiny_gltf.h>
#define GLM_FORCE_SWIZZLE
#include <glm/gtc/quaternion.hpp>
#include <glm/glm.hpp>
using namespace glm;
struct samplerCube {};

struct PreviewTexture {
    const tinygltf::Image* image = nullptr;
};

inline vec4 samplePreview(PreviewTexture texture, vec2 uv) {
    if (!texture.image) {
        // Lazarov split-sum BRDF fit.
        vec4 fit = (1.f - uv.y) * vec4(-1, -.0275, -.572, .022) +
                   vec4(1, .0425, 1.04, -.04);
        float scale = std::min(fit.x * fit.x, std::exp2(-9.28f * uv.x)) * fit.x + fit.y;
        return vec4(-1.04f * scale + fit.z, 1.04f * scale + fit.w, 0, 1);
    }
    const auto& image = *texture.image;
    vec2 p = fract(uv) * vec2(image.width, image.height) - .5f;
    ivec2 base = ivec2(floor(p));
    auto fetch = [&](int dx, int dy) {
        int x = (base.x + dx + image.width) % image.width;
        int y = (base.y + dy + image.height) % image.height;
        const auto* pixel = image.image.data() + (y * image.width + x) * image.component;
        return vec4(pixel[0], pixel[1], pixel[2],
                    image.component == 4 ? pixel[3] : 255) / 255.f;
    };
    vec2 f = fract(p);
    return mix(mix(fetch(0, 0), fetch(1, 0), f.x),
               mix(fetch(0, 1), fetch(1, 1), f.x), f.y);
}

struct PreviewEnvironment {
    std::vector<std::vector<vec4>> levels;

    void load(const std::filesystem::path& file) {
        struct KtxHeader {
            char identifier[12];
            uint32_t endianness;
            uint32_t glType;
            uint32_t glTypeSize;
            uint32_t glFormat;
            uint32_t internalFormat;
            uint32_t baseInternalFormat;
            uint32_t width;
            uint32_t height;
            uint32_t depth;
            uint32_t arrayElements;
            uint32_t faces;
            uint32_t mipLevels;
            uint32_t keyValueBytes;
        };
        static_assert(sizeof(KtxHeader) == 64);

        std::ifstream stream(file, std::ios::binary);
        KtxHeader header{};
        if (!stream.read(reinterpret_cast<char*>(&header), sizeof header) ||
            header.internalFormat != 0x881a || header.width != 512 ||
            header.height != 512 || header.faces != 6 || header.mipLevels != 10) {
            throw std::runtime_error("Expected Papermill RGBA16F cubemap");
        }

        stream.seekg(header.keyValueBytes, std::ios::cur);
        for (uint32_t mip = 0; mip < header.mipLevels; ++mip) {
            const uint32_t size = header.width >> mip;
            const uint32_t expectedFaceBytes = size * size * sizeof(uvec2);
            uint32_t faceBytes;
            if (!stream.read(reinterpret_cast<char*>(&faceBytes), sizeof faceBytes) ||
                faceBytes != expectedFaceBytes) {
                throw std::runtime_error("Invalid KTX face size");
            }

            std::vector<uvec2> packed(header.faces * size * size);
            const auto packedBytes = static_cast<std::streamsize>(
                packed.size() * sizeof(uvec2));
            if (!stream.read(reinterpret_cast<char*>(packed.data()), packedBytes)) {
                throw std::runtime_error("Incomplete KTX mip");
            }

            auto& level = levels.emplace_back();
            level.reserve(packed.size());
            for (const auto& pixel : packed) {
                level.emplace_back(unpackHalf2x16(pixel.x), unpackHalf2x16(pixel.y));
            }
        }
    }

    vec4 sample(vec3 direction, float lod) const {
        const vec3 absDirection = abs(direction);
        const int majorAxis = absDirection.x >= absDirection.y && absDirection.x >= absDirection.z
            ? 0
            : absDirection.y >= absDirection.z ? 1 : 2;
        const int face = 2 * majorAxis + (direction[majorAxis] < 0);
        const vec2 faceCoordinates[] = {
            {-direction.z, -direction.y}, {direction.z, -direction.y},
            {direction.x, direction.z}, {direction.x, -direction.z},
            {direction.x, -direction.y}, {-direction.x, -direction.y}
        };
        const vec2 uv = faceCoordinates[face] * (.5f / absDirection[majorAxis]) + .5f;

        auto sampleLevel = [&](int mipLevel) {
            const int size = 512 >> mipLevel;
            const vec2 pixel = uv * float(size) - .5f;
            const ivec2 base = ivec2(floor(pixel));
            auto fetch = [&](int x, int y) {
                const ivec2 coordinate = clamp(
                    base + ivec2(x, y), ivec2(0), ivec2(size - 1));
                return levels[mipLevel][(face * size + coordinate.y) * size + coordinate.x];
            };
            const vec2 fraction = fract(pixel);
            return mix(mix(fetch(0, 0), fetch(1, 0), fraction.x),
                       mix(fetch(0, 1), fetch(1, 1), fraction.x), fraction.y);
        };

        lod = clamp(lod, 0.f, 9.f);
        const int lowerMip = int(lod);
        const int upperMip = std::min(9, lowerMip + 1);
        return mix(sampleLevel(lowerMip), sampleLevel(upperMip), fract(lod));
    }
} environment;

inline vec4 samplePreview(samplerCube, vec3 direction) {
    return environment.sample(direction, 8.f);
}
inline vec4 samplePreview(samplerCube, vec3 direction, float lod) {
    return environment.sample(direction, lod);
}

struct PreviewVertex {
    vec3 position;
    vec3 normal;
    vec2 uv;
    vec2 screenPosition;
};

struct PreviewFragment {
    int indexOffset = -1;
    vec3 barycentrics{};
    float depth = 0.f;
};

struct PreviewDerivatives {
    vec3 positionDx;
    vec3 positionDy;
    vec2 uvDx;
    vec2 uvDy;
} derivatives;

inline vec3 previewDx(vec3) { return derivatives.positionDx; }
inline vec3 previewDy(vec3) { return derivatives.positionDy; }
inline vec2 previewDx(vec2) { return derivatives.uvDx; }
inline vec2 previewDy(vec2) { return derivatives.uvDy; }

struct PreviewScene {
    tinygltf::Model model;
    std::vector<PreviewVertex> vertices;
    std::vector<unsigned short> indices;
    std::vector<PreviewFragment> fragments;
    float focal;

    template<class T>
    std::vector<T> read(int accessorIndex) const {
        const auto& acc = model.accessors.at(accessorIndex);
        const auto& view = model.bufferViews.at(acc.bufferView);
        const auto& data = model.buffers.at(view.buffer).data;
        const size_t offset = view.byteOffset + acc.byteOffset;
        if (acc.ByteStride(view) != sizeof(T) || offset > data.size() ||
            acc.count > (data.size() - offset) / sizeof(T))
            throw std::runtime_error("Unexpected helmet attribute layout");
        std::vector<T> values(acc.count);
        std::memcpy(values.data(), data.data() + offset, values.size() * sizeof(T));
        return values;
    }
    void load(const std::filesystem::path& dataDirectory, int width, int height) {
        environment.load(dataDirectory / "environments/papermill.ktx");
        tinygltf::TinyGLTF loader;
        std::string error;
        if (!loader.LoadASCIIFromFile(&model, &error, nullptr,
            (dataDirectory / "models/DamagedHelmet/glTF-Embedded/DamagedHelmet.gltf").string()))
            throw std::runtime_error(error);
        const auto& mesh = model.meshes.at(0).primitives.at(0);
        indices = read<unsigned short>(mesh.indices);
        auto positions = read<vec3>(mesh.attributes.at("POSITION"));
        auto normals = read<vec3>(mesh.attributes.at("NORMAL"));
        auto uvs = read<vec2>(mesh.attributes.at("TEXCOORD_0"));
        const auto& q = model.nodes.at(0).rotation;
        mat3 rotation = mat3_cast(quat(q.at(3), q.at(0), q.at(1), q.at(2)));
        vec3 low(FLT_MAX), high(-FLT_MAX);
        for (auto& p : positions) {
            p = rotation * p;
            low = min(low, p);
            high = max(high, p);
        }
        vec3 extent = high - low;
        float scale = .5f / std::max({extent.x, extent.y, extent.z});
        focal = .5f * height / std::tan(radians(22.5f));
        for (size_t i=0; i<positions.size(); ++i) {
            vec3 p = (positions[i] - .5f * (low + high)) * scale;
            p.y = -p.y;
            const vec2 screenPosition =
                vec2(width, height) * .5f + vec2(p) * focal / (1.f - p.z);
            vertices.push_back({
                p,
                normalize(rotation * normals.at(i)),
                uvs.at(i),
                screenPosition
            });
        }
        fragments.resize(width * height);
        for (int i = 0; i < int(indices.size()); i += 3) {
            auto& a = vertices.at(indices.at(i));
            auto& b = vertices.at(indices.at(i + 1));
            auto& c = vertices.at(indices.at(i + 2));
            mat2 edges(b.screenPosition - a.screenPosition,
                       c.screenPosition - a.screenPosition);
            if (std::abs(determinant(edges)) < 1e-7f) continue;
            mat2 inv = inverse(edges);
            ivec2 lo(max(vec2(0), min(a.screenPosition,
                                     min(b.screenPosition, c.screenPosition))));
            ivec2 hi(min(vec2(width - 1, height - 1),
                         max(a.screenPosition, max(b.screenPosition, c.screenPosition))));
            vec3 invZ = 1.f / (1.f - vec3(a.position.z, b.position.z, c.position.z));
            for (int y = lo.y; y <= hi.y; ++y) {
                for (int x = lo.x; x <= hi.x; ++x) {
                    const vec2 barycentric = inv * (vec2(x, y) + .5f - a.screenPosition);
                    const vec3 weights(
                        1.f - barycentric.x - barycentric.y, barycentric);
                    if (any(lessThan(weights, vec3(-1e-6f)))) {
                        continue;
                    }

                    const float depth = dot(weights, invZ);
                    auto& fragment = fragments[y * width + x];
                    if (depth > fragment.depth) {
                        fragment = {i, weights * invZ / depth, depth};
                    }
                }
            }
        }
    }
};


struct ShaderMaterial;
extern ShaderMaterial materials[1];

struct PreviewOutput : vec4 {
    using vec4::operator=;
    struct RGB {
        vec4& pixel;
        void operator=(vec3 color) { pixel = vec4(color, pixel.a); }
    };
    RGB rgb() { return {*this}; }
    vec4& rgba() { return *this; }
} outColor;

#undef M_PI
#define PBR_CPU_PREVIEW
#define layout(...)
#define uniform struct
#define in
#define out
#define discard return
#define xyz xyz()
#define rgb rgb()
#define rgba rgba()
#define rrr rrr()
#define bbb bbb()
#define ggg ggg()
#define sampler2D PreviewTexture
#define texture samplePreview
#define textureLod samplePreview
#define dFdx previewDx
#define dFdy previewDy
#include "material_pbr.frag"
#undef PBR_CPU_PREVIEW
#undef layout
#undef uniform
#undef in
#undef out
#undef discard
#undef xyz
#undef rgb
#undef rgba
#undef rrr
#undef bbb
#undef ggg
#undef sampler2D
#undef texture
#undef textureLod
#undef dFdx
#undef dFdy

ShaderMaterial materials[1]{};

int main() try {
    const auto root = std::filesystem::absolute(__FILE__).parent_path().parent_path().parent_path();
    constexpr int width = 1920;
    constexpr int height = 1080;
    PreviewScene scene;
    scene.load(root / "data", width, height);
    inColor0 = vec4(1);
    ubo.camPos = vec3(0, 0, 1);
    float xAngle = radians(75.f), yAngle = radians(-40.f);
    uboParams.lightDir = vec4(sin(xAngle) * cos(yAngle), sin(yAngle),
                              cos(xAngle) * cos(yAngle), 0);
    uboParams.gamma = 2.2f;
    uboParams.exposure = 4.5f;
    uboParams.prefilteredCubeMipLevels = 10.f;
    uboParams.scaleIBLAmbient = 1.f;

    const auto& gltfMaterial = scene.model.materials.at(0);
    const auto& pbr = gltfMaterial.pbrMetallicRoughness;
    auto bindMap = [&](PreviewTexture& target, const auto& slot) {
        target.image = &scene.model.images.at(scene.model.textures.at(slot.index).source);
        return slot.texCoord;
    };
    auto& material = materials[0];
    material.baseColorFactor = vec4(1);
    material.emissiveFactor = vec4(1);
    material.emissiveStrength = 1.f;
    material.roughnessFactor = pbr.roughnessFactor;
    material.metallicFactor = pbr.metallicFactor;
    material.baseColorTextureSet = bindMap(colorMap, pbr.baseColorTexture);
    material.physicalDescriptorTextureSet = bindMap(physicalDescriptorMap, pbr.metallicRoughnessTexture);
    material.normalTextureSet = bindMap(normalMap, gltfMaterial.normalTexture);
    material.occlusionTextureSet = bindMap(aoMap, gltfMaterial.occlusionTexture);
    material.emissiveTextureSet = bindMap(emissiveMap, gltfMaterial.emissiveTexture);

    constexpr int centerX = width / 2;
    constexpr int centerY = height / 2;

    std::vector<unsigned char> pixels(width * height * 4);
    auto renderPixel = [&](int offsetX, int offsetY) {
        const int x = centerX + offsetX;
        const int y = centerY + offsetY;
        if (x < 0 || x >= width || y < 0 || y >= height) {
            return;
        }

        const auto& fragment = scene.fragments[y * width + x];
        if (fragment.indexOffset < 0) {
            const vec3 ray(offsetX + .5f, offsetY + .5f, -scene.focal);
            outColor = SRGBtoLINEAR(tonemap(environment.sample(ray, 1.5f)));
        } else {
            const int index = fragment.indexOffset;
            const auto& first = scene.vertices[scene.indices[index]];
            const auto& second = scene.vertices[scene.indices[index + 1]];
            const auto& third = scene.vertices[scene.indices[index + 2]];
            const vec3 barycentrics = fragment.barycentrics;
            inWorldPos = first.position * barycentrics.x +
                         second.position * barycentrics.y +
                         third.position * barycentrics.z;
            inNormal = first.normal * barycentrics.x +
                       second.normal * barycentrics.y +
                       third.normal * barycentrics.z;
            inUV0 = first.uv * barycentrics.x +
                    second.uv * barycentrics.y +
                    third.uv * barycentrics.z;

            const mat2 inverseEdges = inverse(mat2(
                second.screenPosition - first.screenPosition,
                third.screenPosition - first.screenPosition));
            auto gradient = [&](const auto& firstValue, const auto& secondValue,
                                const auto& thirdValue, const auto& value, vec2 delta) {
                return ((firstValue - value) * ((-delta.x - delta.y) / (1.f - first.position.z)) +
                        (secondValue - value) * (delta.x / (1.f - second.position.z)) +
                        (thirdValue - value) * (delta.y / (1.f - third.position.z))) /
                       fragment.depth;
            };
            derivatives.positionDx = gradient(
                first.position, second.position, third.position, inWorldPos, inverseEdges[0]);
            derivatives.positionDy = gradient(
                first.position, second.position, third.position, inWorldPos, inverseEdges[1]);
            derivatives.uvDx = gradient(first.uv, second.uv, third.uv, inUV0, inverseEdges[0]);
            derivatives.uvDy = gradient(first.uv, second.uv, third.uv, inUV0, inverseEdges[1]);
            shader();
        }

        const int offset = (y * width + x) * 4;
        for (int channel = 0; channel < 4; ++channel) {
            float value = std::clamp(outColor[channel], 0.0f, 1.0f);
            if (channel < 3) {
                value = value <= .0031308f
                    ? 12.92f * value
                    : 1.055f * std::pow(value, 1.f / 2.4f) - .055f;
            }
            pixels[offset + channel] = static_cast<unsigned char>(value * 255.0f + 0.5f);
        }

    };

    for (int diamondDistance = 0;
         diamondDistance <= centerX + centerY;
         ++diamondDistance) {
        const int verticalLimit = std::min(diamondDistance, centerY);
        for (int offsetY = -verticalLimit; offsetY <= verticalLimit; ++offsetY) {
            const int offsetX = diamondDistance - std::abs(offsetY);
            if (offsetX > centerX) {
                continue;
            }

            renderPixel(-offsetX, offsetY);
            if (offsetX != 0) {
                renderPixel(offsetX, offsetY);
            }
        }
    }

    const auto output = root / "mem/figure/material_pbr.png";
    std::filesystem::create_directories(output.parent_path());

    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;

    void* png = dlopen("libpng16.so.16", RTLD_NOW);
    if (!png) {
        return 1;
    }
    auto writePng = reinterpret_cast<decltype(&png_image_write_to_file)>(
        dlsym(png, "png_image_write_to_file"));
    if (!writePng) {
        dlclose(png);
        return 1;
    }
    const int saved = writePng(&image, output.c_str(), 0, pixels.data(), 0, nullptr);
    dlclose(png);
    if (!saved) {
        return 1;
    }
    
    return 0;
}
catch (const std::exception& e) {
    return 1;
}
