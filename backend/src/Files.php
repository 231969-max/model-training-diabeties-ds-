<?php

declare(strict_types=1);

namespace Diabetes;

final class Files
{
    public static function read(string $path): string
    {
        $content = is_file($path) ? file_get_contents($path) : false;
        return $content !== false ? $content : throw new \RuntimeException("Cannot read $path");
    }

    /** @return array<string, mixed> */
    public static function json(string $path): array
    {
        return json_decode(self::read($path), true, 512, JSON_THROW_ON_ERROR);
    }
}
