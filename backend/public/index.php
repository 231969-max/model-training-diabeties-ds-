<?php

declare(strict_types=1);

use Diabetes\App;

require __DIR__ . '/../vendor/autoload.php';

$origins = getenv('CORS_ALLOWED_ORIGINS') ?: 'http://localhost:4200,http://127.0.0.1:4200';
$app = new App(__DIR__ . '/../models', array_map('trim', explode(',', $origins)));

$response = $app->handle(
    $_SERVER['REQUEST_METHOD'],
    parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH) ?: '/',
    file_get_contents('php://input') ?: '',
    $_SERVER['HTTP_ORIGIN'] ?? null,
);

http_response_code($response->status);
foreach ($response->headers as $name => $value) {
    header("$name: $value");
}
echo $response->body;
