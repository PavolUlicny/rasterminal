#include "src/import/formats/assimp_io.h"

#include "src/import/formats/assimp_hierarchy.h"
#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <assimp/DefaultIOSystem.h>
#include <assimp/Exceptional.h>
#include <assimp/IOStream.hpp>
#include <assimp/IOSystem.hpp>
#include <assimp/types.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <ios>
#include <istream>
#include <memory>
#include <string>
#include <system_error>

namespace importer::assimp
{
    namespace
    {
        // Keeps its own position, since every reader of a document shares one stream.
        class DocumentStream final : public Assimp::IOStream
        {
          public:
            explicit DocumentStream(Document &document) : document_(&document)
            {
                std::istream &in = document.text();
                in.seekg(0, std::ios::end);
                size_ = static_cast<size_t>(std::max<std::streamoff>(in.tellg(), 0));
            }

            size_t Read(void *buffer, size_t size, size_t count) override
            {
                if (size == 0)
                {
                    return 0;
                }
                const size_t items = std::min(count, (size_ - position_) / size);
                std::istream &in = document_->text();
                in.seekg(static_cast<std::streamoff>(position_));
                in.read(static_cast<char *>(buffer), static_cast<std::streamsize>(items * size));
                const size_t read = static_cast<size_t>(in.gcount()) / size;
                position_ += read * size;
                return read;
            }

            size_t Write(const void * /*buffer*/, size_t /*size*/, size_t /*count*/) override { return 0; }

            aiReturn Seek(size_t offset, aiOrigin origin) override
            {
                const size_t base = origin == aiOrigin_SET ? 0 : (origin == aiOrigin_CUR ? position_ : size_);
                // As with MemoryIOStream, an offset from the end counts backwards.
                const bool inside = origin == aiOrigin_END ? offset <= size_ : offset <= size_ - base;
                if (!inside)
                {
                    return aiReturn_FAILURE;
                }
                position_ = origin == aiOrigin_END ? size_ - offset : base + offset;
                return aiReturn_SUCCESS;
            }

            [[nodiscard]] size_t Tell() const override { return position_; }
            [[nodiscard]] size_t FileSize() const override { return size_; }
            void Flush() override {}

          private:
            Document *document_;
            size_t size_ = 0;
            size_t position_ = 0;
        };

        class DocumentIo final : public Assimp::IOSystem
        {
          public:
            explicit DocumentIo(Document &document) : document_(&document) {}

            bool Exists(const char *file) const override { return document_->path() == file; }
            [[nodiscard]] char getOsSeparator() const override { return '/'; }

            Assimp::IOStream *Open(const char *file, const char * /*mode*/) override
            {
                return Exists(file) ? std::make_unique<DocumentStream>(*document_).release() : nullptr;
            }

            void Close(Assimp::IOStream *stream) override { const std::unique_ptr<Assimp::IOStream> closed(stream); }

          private:
            Document *document_;
        };

        // The X3D reader enters the directory of each file it opens and leaves it when done.
        class X3dIo final : public Assimp::IOSystem
        {
          public:
            bool Exists(const char *file) const override { return files_.Exists(file); }
            [[nodiscard]] char getOsSeparator() const override { return files_.getOsSeparator(); }

            Assimp::IOStream *Open(const char *file, const char *mode) override
            {
                if (inlines_.inside())
                {
                    if (const std::string reason = inlines_.open(file); !reason.empty())
                    {
                        throw DeadlyImportError(reason);
                    }
                }
                std::error_code failed;
                return std::filesystem::is_regular_file(platform::utf8_path(file), failed) ? files_.Open(file, mode)
                                                                                           : nullptr;
            }

            void Close(Assimp::IOStream *stream) override { files_.Close(stream); }

            bool ComparePaths(const char *one, const char *second) const override
            {
                return files_.ComparePaths(one, second);
            }

            bool PushDirectory(const std::string &path) override
            {
                inlines_.enter();
                return IOSystem::PushDirectory(path);
            }

            bool PopDirectory() override
            {
                inlines_.leave();
                return IOSystem::PopDirectory();
            }

          private:
            Assimp::DefaultIOSystem files_;
            X3dInlines inlines_;
        };
    } // namespace

    std::unique_ptr<Assimp::IOSystem> x3d_io()
    {
        return std::make_unique<X3dIo>();
    }

    std::unique_ptr<Assimp::IOSystem> document_io(Document &document)
    {
        return std::make_unique<DocumentIo>(document);
    }
} // namespace importer::assimp
