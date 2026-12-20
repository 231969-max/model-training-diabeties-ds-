# Stage 1: install Composer packages. "test" adds the development tools and runs PHPUnit.
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json composer.lock ./
RUN composer install --no-dev --no-interaction --no-progress --no-autoloader
COPY src ./src
RUN composer dump-autoload --no-dev --classmap-authoritative

FROM composer:2 AS vendor-dev
WORKDIR /app
COPY composer.json composer.lock ./
COPY src ./src
RUN composer install --no-interaction --no-progress

FROM php:8.4-cli AS test
WORKDIR /app
COPY . .
COPY --from=vendor-dev /app/vendor ./vendor
CMD ["vendor/bin/phpunit"]

# Final stage: Apache and PHP without Composer, tests or export tools.
FROM php:8.4-apache
RUN mv "$PHP_INI_DIR/php.ini-production" "$PHP_INI_DIR/php.ini" \
 && sed -i 's#/var/www/html#/app/public#' /etc/apache2/sites-available/000-default.conf \
 && printf 'ServerName localhost\nServerTokens Prod\n<Directory /app/public>\n  Require all granted\n  FallbackResource /index.php\n</Directory>\n' > /etc/apache2/conf-enabled/app.conf
WORKDIR /app
COPY --from=vendor /app/vendor ./vendor
COPY public ./public
COPY src ./src
COPY templates ./templates
COPY models ./models
EXPOSE 80
# /api/health returns 503 unless every model file loads.
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=6 \
  CMD ["php", "-r", "exit(@file_get_contents('http://127.0.0.1/api/health') === false ? 1 : 0);"]
