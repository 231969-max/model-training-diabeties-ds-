<?php

declare(strict_types=1);

namespace Diabetes;

/** The client sent a value that cannot be used; the message is safe to return to the client. */
final class InvalidInput extends \RuntimeException
{
}
